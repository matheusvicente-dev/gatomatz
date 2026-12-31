"""Autonomous behavior, physics, and interaction state machine for the desktop cat."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random

from sprites import (
    ANIM_FRAME_COUNTS,
    DRAG_LIFT_PIVOTS,
    DRAG_LIFT_VISIBLE_X,
    EDGE_HIDE_HEAD_X,
    FLOOR_Y_RATIO,
    HANG_CENTRE_OF_MASS,
    HANG_TOP_GRIP_Y,
    MASTER_FPS,
    MOUTH,
    PROP_WIDTH,
    TRANSITION_FRAME_COUNTS,
    VISIBLE_X,
)
from win_screen import ScreenMetrics

HOVER_INTERACTIONS: tuple[str, ...] = (
    "hover_purr",
    "hover_curious",
    "hover_chase_paw",
    "hover_stretch",
)

CLICK_INTERACTIONS: tuple[str, ...] = (
    "click_meow",
    "click_happy_hop",
    "click_belly_roll",
    "click_holy_blessing",
)

STATIONARY_ANIMATIONS: tuple[str, ...] = (
    "idle_sit",
    "idle_look_around",
    "groom",
    "taskbar_rest",
    "loaf_knead",
    "sleep",
)

SEATED_ANIMATIONS: frozenset[str] = frozenset(STATIONARY_ANIMATIONS)

_LINEAR_MOVE_PHASES: frozenset[str] = frozenset(
    (
        "taskbar_walk",
        "desktop_walk",
        "desktop_trot",
        "desktop_climb_approach",
        "edge_peek_approach",
        "edge_peek_return",
        "corner_approach",
        "edge_react_approach",
        "edge_react_return",
        "scratch_edge_approach",
        "scratch_edge_return",
        "edge_hide_approach",
        "edge_hide_return",
        "prop_approach",
        "ball_return",
        "laser_run",
    )
)

_HORIZONTAL_LOCOMOTION_PHASES: frozenset[str] = _LINEAR_MOVE_PHASES | frozenset(
    ("jump_to_desktop", "jump_to_taskbar", "pounce")
)
_OFFSCREEN_PHASES = frozenset({"edge_hide_approach", "edge_hide", "edge_hide_return"})
# Off the floor, behind the screen edge or with the nose in the bowl, where a reaction pose would not fit.
_BUSY_PHASES = _OFFSCREEN_PHASES | {"desktop_climb", "desktop_hang_top", "pounce", "eat_food", "ball_pick", "ball_drop"}
_LEAP_PHASES = frozenset({"jump_to_desktop", "jump_to_taskbar"})

VALID_MODES: tuple[str, ...] = ("roam_all", "taskbar_only")
Caret = tuple[int, int, int, int]  # text cursor: x, top, bottom, handle of the window it is in
Ledge = tuple[int, int, int, int]  # top edge of an open app window: left, right, y, window handle
HUNT_CHANCE = 0.5  # of going after a restless pointer in reach, whenever the cat picks something to do on the floor
HUNT_COOLDOWN_SEC = 30.0
HUNT_NEAR, HUNT_FAR, HUNT_HIGH = 0.7, 3.2, 1.6  # reach sideways and above the floor, in sprites
PREY_RESTS_SEC = 2.0  # a pointer that has not moved for this long is no prey
PEEK_SLIDE_SEC = 0.35  # sliding the head out from behind the screen edge, and back
WINDOW_CHANCE = 0.6  # leaps off the floor that aim at an open window, when there is one to stand on
LEAP_FAR = 2.0  # sideways reach, in sprites, of a floor-only cat leaping at a window: it walks up to the others
LEAP_CHANCE = 0.2  # of a floor-only cat going for an open window, whenever it picks something to do
HANG_CHANCE = 0.45  # climbs that go all the way up, to hang from the top of the screen
HOVER_COOLDOWN_SEC = 1.6
TYPING_STEPS = 3  # moves of the text cursor in a row that count as typing: a click or a page scroll is just one
TYPING_STEP_SEC = 2.0  # longest pause between those
TYPING_RESTS_SEC = 8.0  # stopping to think for this long is still typing
TYPING_NEAR = 1.5  # close enough to the text cursor, sideways, in sprites: no following every word
TYPING_CLEAR = 2.0  # room left around it, in sprites, when the cat is on the line being written

EAT_SEC = 7.0  # a full bowl
BOWL_STAYS_SEC, BALL_STAYS_SEC = 5.0, 30.0  # on the floor once the cat is done with them
PROP_FADE_SEC = 0.5
BOWL_AHEAD = 0.018  # of the mouth, in sprites
BALL_GRAB_LIFT, BALL_GRAB_SEC = 0.03, 0.2  # from the floor up to the mouth, in sprites
BALL_BOUNCE, BALL_WALL_BOUNCE = 0.55, 0.6  # speed kept
BALL_ROLL_SEC = 0.7  # rolling speed fades this fast
NIGHT_NAP_CHANCE, NIGHT_NAP_SEC = 0.5, (25.0, 60.0)
NEWS_SEC = 5.0

TASKBAR_WALK_SPEED = 118.0
DESKTOP_WALK_SPEED = 132.0
TROT_RUN_SPEED = 152.0
MAX_TROT_DISTANCE = 420.0
CLIMB_SPEED = 70.0
EASE_RAMP_FRACTION = 0.18

# Play once and hold the last frame; every other animation loops.
_ONE_SHOT_ANIMS = frozenset({"corner_stretch", "edge_react", "fall_twist", "wake_yawn"})

# Ground covered by one gait cycle, in sprite widths: stride / duty / ORTHO_SCALE (estudio-3d/anims.py, cat_anatomy.py).
_CYCLE_LENGTH: dict[str, float] = {"walk": 0.17 / 0.58 / 0.92, "trot_run": 0.20 / 0.45 / 0.92}
GAITS = frozenset(_CYCLE_LENGTH)

# Maps each interaction to (bubble_text, duration_sec, [(kind, rx, ry, vx, vy, max_life, text), ...])
# rx/ry are fractions of the sprite, placed around the head of each 3D pose as it faces right (mirrored when facing left).
_INTERACTION_SPECS: dict[
    str,
    tuple[str, float, tuple[tuple[str, float, float, float, float, float, str | None], ...]],
] = {
    "hover_purr": (
        "prrr~",
        1.35,
        (
            ("heart", 0.34, 0.54, -5.0, -9.0, 1.25, None),
            ("heart", 0.86, 0.50, 5.0, -8.5, 1.15, None),
        ),
    ),
    "hover_curious": (
        "Hum?",
        1.25,
        (("question", 0.84, 0.50, 4.5, -8.0, 1.20, None),),
    ),
    "hover_chase_paw": (
        "paf!",
        1.15,
        (
            ("swish", 0.84, 0.62, 8.0, -7.0, 0.90, None),
            ("sparkle", 0.36, 0.52, -6.0, -9.5, 0.95, None),
        ),
    ),
    "hover_stretch": (
        "aaaah~",
        1.40,
        (
            ("sparkle", 0.32, 0.56, -3.0, -9.0, 1.25, None),
            ("sparkle", 0.92, 0.60, 6.0, -9.0, 1.25, None),
        ),
    ),
    "click_meow": (
        "Miau!",
        1.45,
        (
            ("note", 0.34, 0.54, -6.0, -10.0, 1.25, None),
            ("note", 0.86, 0.48, 6.0, -11.5, 1.35, None),
        ),
    ),
    "click_happy_hop": (
        "Eba!",
        1.20,
        (
            ("star", 0.32, 0.35, -7.5, -11.0, 1.15, None),
            ("star", 0.94, 0.46, 7.5, -11.0, 1.15, None),
        ),
    ),
    "click_belly_roll": (
        "Carinho!",
        1.55,
        (
            ("heart", 0.32, 0.62, -5.5, -10.0, 1.40, None),
            ("heart", 0.90, 0.66, 5.5, -11.0, 1.45, None),
        ),
    ),
    "click_holy_blessing": (  # the halo is part of the 3D pose
        "Bênção felina!",
        1.85,
        (
            ("cross_glow", 0.87, 0.58, 0.0, -4.5, 1.65, None),
            ("sparkle", 0.32, 0.56, -6.5, -9.5, 1.45, None),
            ("sparkle", 0.86, 0.80, 6.5, -5.0, 1.45, None),
        ),
    ),
}
_PARTY = (
    ("star", 0.32, 0.50, -7.5, -11.0, 2.0, None),
    ("heart", 0.60, 0.42, 0.0, -12.0, 2.2, None),
    ("star", 0.92, 0.46, 7.5, -11.0, 2.0, None),
)
_KNEAD_HEARTS = (
    ("heart", 0.34, 0.54, -4.5, -9.0, 1.25, None),
    ("heart", 0.86, 0.50, 4.5, -9.5, 1.30, None),
)
_DIZZY_STARS = (
    ("star", 0.60, 0.50, -7.0, -6.0, 1.30, None),
    ("star", 0.90, 0.50, 7.0, -6.0, 1.30, None),
    ("star", 0.75, 0.44, 0.0, -9.0, 1.50, None),
)


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


JUMP_GRAVITY = 2400.0  # px/s^2: one gravity for every jump keeps hops and big leaps consistent
JUMP_CROUCH_SEC = 0.12  # coiled crouch before take-off (jump phase 0-1)
JUMP_LAND_SEC = 0.24  # cushioned landing + settle (jump phase 6-8)

LIFT_SEC = 0.22  # fastest lift from standing to hanging (and back): quick, yet no drag_lift pose is skipped
HANG_FADE_SEC = 0.1  # swing and leg lag ease in once hanging, and out before the paws reach for the floor
SWING_MAX = math.radians(35.0)
SWING_DAMPING = 1.5  # 1/s: a few swings, then still
LEG_SPRING, LEG_DAMPING = 200.0, 14.0  # legs and tail follow the body faster than it swings, so they trail it
LEG_LAG_GAIN = 3.0  # radians of trailing -> "dragged" lag axis
TILT_SETTLE_DEG_PER_SEC = 35.0 / 0.15  # once let go, the body rights itself within 0.15 s

FALL_SPEED_MAX = 980.0  # px/s downward
HAND_SMOOTH_SEC = 0.05  # a hand that rests for a moment before letting go drops the cat instead of throwing it
THROW_SPEED = 700.0  # px/s at release from which the cat is thrown
THROW_MAX_X, THROW_MAX_UP = 2600.0, 1800.0  # px/s
TWIST_SEC = ANIM_FRAME_COUNTS["fall_twist"] / MASTER_FPS  # turning over in the air, from upside down to paws first
WALL_BOUNCE = 0.25  # speed kept after hitting the screen edge
BONK_SPEED, BONK_DIZZY_SPEED = 500.0, 1000.0  # px/s into the wall that hurts, and that leaves the cat dizzy
SLIDE_SEC = 0.06  # skid after a thrown landing
OFF_WALL_RATE = 20.0  # 1/s: let go against the screen edge, the cat makes room as fast as its body opens out
SHAKE_SPEED = 600.0  # px/s sideways that counts as shaking once it reverses
SHAKES_TO_DIZZY, SHAKES_FORGOTTEN_PER_SEC = 5.0, 2.0
DIZZY_SEC = 2.0 * ANIM_FRAME_COUNTS["dizzy"] / MASTER_FPS


def _plan_jump(y0: float, y1: float, clear: float) -> tuple[float, float, float, float, float]:
    """Ballistic jump from y0 to y1 whose apex clears the higher end by ``clear`` px.

    Returns ``(y0, y1, apex_y, time_to_apex, flight_time)``; x moves linearly in time, so the
    path is a true parabola under JUMP_GRAVITY.
    """
    apex = min(y0, y1) - max(0.0, clear)
    t1 = math.sqrt(2.0 * (y0 - apex) / JUMP_GRAVITY)
    return y0, y1, apex, t1, t1 + math.sqrt(2.0 * (y1 - apex) / JUMP_GRAVITY)


def _jump_total_sec(plan: tuple[float, float, float, float, float]) -> float:
    return JUMP_CROUCH_SEC + plan[4] + JUMP_LAND_SEC


def _jump_frame_at(phase: float) -> int:
    """Sprite frame for a jump phase: 0-1 crouch, 1-6 flight, 6-8 landing (matches a_jump in estudio-3d/anims.py)."""
    count = ANIM_FRAME_COUNTS["jump"]
    return min(count - 1, int(phase / 8.0 * count))


def _jump_sample(elapsed: float, plan: tuple[float, float, float, float, float]) -> tuple[float, float, int]:
    """``(horizontal progress 0..1, y, jump frame)`` at ``elapsed``: crouch -> parabola -> landing."""
    y0, y1, apex, t1, flight = plan
    t = elapsed - JUMP_CROUCH_SEC
    if t <= 0.0:
        return 0.0, y0, _jump_frame_at(elapsed / JUMP_CROUCH_SEC)
    if t < flight:
        u = t / flight
        return u, apex + 0.5 * JUMP_GRAVITY * (t - t1) ** 2, _jump_frame_at(1.0 + 5.0 * u)
    return 1.0, y1, _jump_frame_at(6.0 + 2.0 * (t - flight) / JUMP_LAND_SEC)


def _ease_cubic_trapezoid(progress: float, ramp: float = EASE_RAMP_FRACTION) -> float:
    """C2-continuous ease-in / linear / ease-out curve with cubic ramps at both ends."""
    p = max(0.0, min(1.0, progress))
    r = max(0.01, min(0.45, ramp))
    v_cruise = 1.0 / (1.0 - (2.0 / 3.0) * r)
    if p < r:
        s = p / r
        return v_cruise * r * (s * s - (s * s * s) / 3.0)
    if p > 1.0 - r:
        u = (1.0 - p) / r
        return 1.0 - v_cruise * r * (u * u - (u * u * u) / 3.0)
    return v_cruise * r * (2.0 / 3.0) + v_cruise * (p - r)


@dataclass
class Particle:
    """Floating VFX particle emitted around the cat in sprite-relative coords."""

    kind: str
    x: float
    y: float
    vx: float
    vy: float
    life: float
    max_life: float
    text: str | None = None


@dataclass
class Prop:
    """Bowl or ball on the screen; only one at a time. ``x`` is its centre and ``y`` its lowest point."""

    kind: str  # "bowl" or "ball"
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    angle: float = 0.0  # of the ball, degrees clockwise
    full: float = 1.0  # food left
    carried: bool = False  # in the cat's mouth: main.py places it by the frame on screen
    home_x: float = 0.0  # where the ball is brought back to
    left: float | None = None  # seconds until it is gone, once the cat is done with it
    bounces: int = 0


@dataclass
class CatRenderState:
    """Snapshot consumed by the tkinter renderer on every frame."""

    x: int
    y: int
    anim: str
    facing: str
    frame_idx: int
    particles: list[Particle]
    bubble_text: str | None
    mode: str
    stationary: bool = False
    summoned: bool = False
    dissolve: float = 0.0  # seconds of cross-fade, when this frame does not follow from the previous one
    tilt_deg: float = 0.0  # counter-clockwise on screen, around ``pivot``
    pivot: tuple[float, float] = (0.0, 0.0)  # sprite px, already mirrored for facing left


class _ShuffledBag:
    """Yields every option in shuffled order without back-to-back repeats."""

    def __init__(self, items: tuple[str, ...], rng: random.Random) -> None:
        self._items = items
        self._rng = rng
        self._bag: list[str] = []
        self._last: str | None = None

    def next(self) -> str:
        if not self._bag:
            self._bag = list(self._items)
            self._rng.shuffle(self._bag)
            if self._last is not None and len(self._bag) > 1 and self._bag[-1] == self._last:
                self._bag[0], self._bag[-1] = self._bag[-1], self._bag[0]
        choice = self._bag.pop()
        self._last = choice
        return choice


class CatBrain:
    """State machine managing desktop roaming, taskbar perching, and interactions."""

    def __init__(self, metrics: ScreenMetrics, sprite_w: int, sprite_h: int) -> None:
        self._rng = random.Random(42)
        self._hover_bag = _ShuffledBag(HOVER_INTERACTIONS, self._rng)
        self._click_bag = _ShuffledBag(CLICK_INTERACTIONS, self._rng)
        self._stationary_bag = _ShuffledBag(STATIONARY_ANIMATIONS, self._rng)
        self._taskbar_idle_bag = _ShuffledBag(
            (
                "taskbar_sit",
                "idle_look_around",
                "taskbar_rest",
                "taskbar_groom",
                "taskbar_loaf_knead",
                "taskbar_sleep",
            ),
            self._rng,
        )
        self._taskbar_action_bag = _ShuffledBag(
            (
                "taskbar_walk",
                "taskbar_walk",
                "edge_peek",
                "corner_stretch",
                "edge_react",
                "scratch_edge",
                "play_yarn",
                "chase_butterfly",
                "box_sit",
                "edge_hide",
                "jump_to_desktop",
                "jump_to_desktop",
            ),
            self._rng,
        )
        self._desktop_action_bag = _ShuffledBag(
            (
                "desktop_walk",
                "desktop_walk",
                "desktop_trot",
                "desktop_climb",
                "edge_peek",
                "edge_react",
                "scratch_edge",
                "play_yarn",
                "chase_butterfly",
                "loaf_knead",
                "idle_look_around",
            ),
            self._rng,
        )

        self.metrics = metrics
        self.sprite_w = max(1, int(sprite_w))
        self.sprite_h = max(1, int(sprite_h))
        self.mode = "roam_all"
        self.stationary = False
        self.summoned = False

        self.x = float(self._clamp_x((metrics.taskbar_left + metrics.taskbar_right - self.sprite_w) // 2))
        self.y = float(self._ledge_y())
        self.anim = "idle_sit"
        self.facing = "right"
        self._anim_time = 0.0
        self.frame_idx = 0

        self.particles: list[Particle] = []
        self.bubble_text: str | None = None
        self._bubble_timer = 0.0

        self._held = False  # still moving to the pose of the current animation
        self._hover_cooldown = 0.0
        self._last_hover_kind: str = HOVER_INTERACTIONS[0]

        self._dragging = False
        self._cursor = (0.0, 0.0)
        self._grab = (0.0, 0.0)  # cursor minus scruff when grabbed; shrinks away as the cat is lifted
        self.lift = 0.0  # drag_lift progress shown: 0 standing, 1 hanging by the scruff
        self._hang = 0.0  # how much swing and leg lag show: 0 whenever a paw may touch the floor
        self._scruff_at = (0.0, 0.0)  # on screen, last tick
        self._bob, self._bob_v = (0.0, 0.0), (0.0, 0.0)  # pendulum mass under the scruff
        self._swing_angle = 0.0
        self._legs, self._legs_v = 0.0, 0.0  # angle the legs and tail point at
        self.tilt = 0.0
        self.pivot = (0.0, 0.0)
        self._off_wall = False  # let go, and maybe still too close to the screen edge for a pose wider than hanging
        self._cursor_was = (0.0, 0.0)  # last tick
        self._hand_v = (0.0, 0.0)  # smoothed cursor velocity while held
        self._shakes, self._shake_side = 0.0, 0.0
        self._dizzy = False  # shows once the cat is back on its paws
        self._mouse, self._mouse_still = (-1e6, -1e6), PREY_RESTS_SEC  # pointer, and seconds since it moved
        self._hunt_cooldown = 0.0
        self._caret: Caret | None = None
        self._caret_still, self._caret_steps = TYPING_RESTS_SEC, 0  # seconds since it moved, and moves in a row
        self._ledges: tuple[Ledge, ...] = ()  # highest first
        self._window: Ledge | None = None  # the one under the paws
        self._leap_window: Ledge | None = None  # the one a leap is heading for
        self._to_the_top = False  # this climb ends hanging from the top of the screen
        self._fall_vx = 0.0
        self._fall_vy = 0.0

        # Active temporary interaction or fall/taskbar-hop state
        self._override_kind: str | None = None  # "hover", "click", "fall", "taskbar_hop", or None
        self._override_timer = 0.0
        self._hop_base_y = self.y
        self._hop_duration = 1.0
        self._on_icon_perch = False
        self._hop_target_y = self.y
        self._hop_start_x = self.x
        self._hop_target_x = self.x
        self._jump_plan = _plan_jump(self.y, self.y, 0.0)
        self._jump_frame: int | None = None  # pins the "jump" sprite frame to the jump's real phase
        self._land_left = 0.0
        self._land_phase = 6.0  # jump phase at touchdown, where the landing takes over
        self._hop_resume_anim = "idle_sit"

        # Autonomous movement state
        self._auto_phase = "taskbar_sit"
        self._phase_timer = 1.4
        self._phase_duration = 1.4
        self._sleep_zzz_timer = 0.0
        self._desktop_steps_left = 0

        self._move_start_x = self.x
        self._move_start_y = self.y
        self._move_target_x = self.x
        self._move_target_y = self.y
        self._climb_target_y = self.y

        self._gait_total = 0  # frames of the current walk or trot, from standing to standing
        self.gait = (0.0, 0)  # (frames walked, total)

        self.prop: Prop | None = None
        self._errand = False  # there is a bowl to empty or a ball to fetch
        self.laser = False  # the pointer is a red dot worth chasing
        self.night = False
        self._news: list[tuple[str, str]] = []  # (kind, text) to tell the user as soon as the cat can
        self.telling: str | None = None  # what main.py must bring the cat to the front for

        # Screen-geometry context
        self._prop_side = "right"  # the cat faces this way at the bowl or ball
        self._edge_side = "left"
        self._edge_return_y = self.y
        self._edge_was_desktop = False

    def _ground_px(self) -> int:
        return int(round(self.sprite_h * FLOOR_Y_RATIO))

    def _max_x(self) -> int:
        return max(0, self.metrics.screen_w - self.sprite_w)

    def _max_y(self) -> int:
        return max(0, self.metrics.screen_h - self._ground_px())

    def _clamp_x(self, val: float) -> float:
        return max(0.0, min(float(self._max_x()), float(val)))

    def _clamp_y(self, val: float) -> float:
        """Up to where a hanging cat's paws hold the very top of the screen: the sprite has some headroom."""
        return max(-HANG_TOP_GRIP_Y * self.sprite_h, min(float(self._max_y()), float(val)))

    def _wall_x(self, anim: str, facing_wall: bool = True, side: str | None = None) -> float:
        """Sprite x that puts the visible body of ``anim`` flush against the screen edge on ``side``."""
        left, right = VISIBLE_X[anim]
        reach = (right if facing_wall else 1.0 - left) * self.sprite_w  # from the sprite side away from the wall
        return reach - self.sprite_w if (side or self._edge_side) == "left" else self.metrics.screen_w - reach

    def _clamp_wall_x(self, val: float) -> float:
        """Like _clamp_x, but lets the transparent margin of a pose at the wall hang off the screen (climbing hangs furthest)."""
        if self._auto_phase in _OFFSCREEN_PHASES or self._dragging or self._off_wall:  # these mind the edge themselves
            return max(-float(self.sprite_w), min(float(self.metrics.screen_w), float(val)))
        return max(self._wall_x("climb_edge", side="left"), min(self._wall_x("climb_edge", side="right"), float(val)))

    def _leap_x(self, x: float) -> float:
        """Closest sprite x to ``x`` where a standing or leaping cat is not cut by the screen edge."""
        left, right = (self._wall_x("jump", self.facing == side, side) for side in ("left", "right"))
        return max(left, min(right, x))

    def _stand_x(self) -> float:
        """Sprite x whose floor counts: let go against the screen edge, the cat is about to step off it."""
        return self._leap_x(self.x) if self._off_wall else self.x

    def _clamp_pos(self) -> None:
        self.x = self._clamp_wall_x(self.x)
        self.y = self._clamp_y(self.y)

    def _ledge_y(self) -> float:
        """Top-left Y coordinate where the cat's paws sit flush on the desktop floor."""
        floor_y = self.metrics.work_bottom
        return self._clamp_y(max(0.0, float(floor_y - self._ground_px())))

    def _icon_zone_overlap_top(self, x_pos: float) -> int | None:
        """Return icon zone top Y if the cat's paws (not its transparent sprite margins) are over one."""
        zones = getattr(self.metrics, "taskbar_icon_zones", ())
        if not self.metrics.taskbar_visible or not zones:
            return None
        # Visible body spans ~0.17-0.68 of the sprite facing right (mirrored facing left), so the
        # cat stands on something only when its body centre is over it, never on a sprite margin.
        center = x_pos + self.sprite_w * (0.44 if self.facing == "right" else 0.56)
        foot_l = center - self.sprite_w * 0.08
        foot_r = center + self.sprite_w * 0.08
        tops: list[int] = []
        for zl, zt, zr, _zb in zones:
            if foot_r > zl and foot_l < zr:
                tops.append(int(zt))
        return min(tops) if tops else None

    def _floor_y_for_x(self, x_pos: float | None = None) -> float:
        """Floor Y at X: base screen floor, or icon top edge when over revealed taskbar icons."""
        base_y = self._ledge_y()
        xp = self.x if x_pos is None else float(x_pos)
        icon_top = self._icon_zone_overlap_top(xp)
        if icon_top is None:
            return base_y
        perch_y = self._clamp_y(max(0.0, float(icon_top - self._ground_px())))
        return min(base_y, perch_y)

    @property
    def uses_windows(self) -> bool:
        """Whether the cat may stand on open windows: whenever it moves around, in either mode."""
        return not self.stationary

    def _landing_x(self, window: Ledge) -> tuple[float, float]:
        """Sprite x range where a leap from here may land on ``window``; may be empty."""
        left, right = self._ledge_x_bounds(window)
        far = LEAP_FAR * self.sprite_w if self.mode == "taskbar_only" else math.inf
        return max(left, self.x - far), min(right, self.x + far)

    def _roomy_windows(self) -> list[Ledge]:
        return [s for s in self._ledges if self._landing_x(s)[0] < self._landing_x(s)[1]]

    def _can_leap(self) -> bool:
        """Whether there is anywhere to jump to from the floor: in floor-only mode, just the open windows."""
        return self.mode == "roam_all" or bool(self._roomy_windows())

    def update_window_ledges(self, ledges: tuple[Ledge, ...]) -> None:
        """Refresh the open windows; one that moved, or was minimised, closed or covered, drops the cat on it."""
        highest = self._clamp_y(-math.inf) + self._ground_px()  # any higher and the sprite would not go up far enough
        self._ledges = ledges = tuple(s for s in ledges if s[2] >= highest)
        if self._window is None or self.airborne:
            return
        self._window = next((s for s in ledges if s[2:] == self._window[2:] and self._is_over(s, self._stand_x())), None)
        if self._window is None:
            self._start_fall()
            self._set_bubble("Ué?!", 1.0)

    def _is_over(self, ledge: Ledge, x: float) -> bool:
        """Whether the paws of a sprite at ``x`` are on ``ledge``."""
        return ledge[0] <= x + 0.3 * self.sprite_w and x + 0.7 * self.sprite_w <= ledge[1]

    def _ledge_x_bounds(self, ledge: Ledge) -> tuple[float, float]:
        """Sprite x range that keeps a lying or walking cat on ``ledge``, a walk's last step included; may be empty."""
        return self._clamp_x(ledge[0] - 0.06 * self.sprite_w), self._clamp_x(ledge[1] - 0.94 * self.sprite_w)

    def _support(self, x: float) -> tuple[float, Ledge | None]:
        """Sprite y on the first thing below the paws at ``x``: an open window, if the cat uses them, or the floor."""
        floor = self._floor_y_for_x(x)
        for ledge in self._ledges if self.uses_windows else ():
            y = self._clamp_y(ledge[2] - self._ground_px())
            if self.y - 2.0 <= y < floor - 2.0 and self._is_over(ledge, x):
                return y, ledge
        return floor, None

    def _settle_on_floor(self) -> None:
        floor = self._floor_y_for_x(self.x)
        if abs(self.y - floor) <= 6.0:  # any further is a hop, see _follow_floor
            self.y = floor
            self._on_icon_perch = self._icon_zone_overlap_top(self.x) is not None

    def _is_on_ledge(self, tolerance: float = 4.0) -> bool:
        if abs(self.y - self._ledge_y()) <= tolerance:
            return True
        if self._on_icon_perch and abs(self.y - self._floor_y_for_x(self.x)) <= tolerance:
            return True
        return False

    def update_taskbar_zones(
        self,
        visible: bool,
        taskbar_top: int,
        icon_zones: tuple[tuple[int, int, int, int], ...],
    ) -> None:
        """Refresh live revealed-taskbar icon zones without altering screen/work bounds."""
        self.metrics.taskbar_visible = bool(visible)
        self.metrics.taskbar_top = int(taskbar_top)
        self.metrics.taskbar_icon_zones = tuple(icon_zones)

    def _work_x_bounds(self) -> tuple[float, float]:
        left = self._clamp_x(self.metrics.work_left + 12)
        right = self._clamp_x(self.metrics.work_right - self.sprite_w - 12)
        if right < left:
            return 0.0, float(self._max_x())
        return left, right

    def _desktop_y_bounds(self) -> tuple[float, float]:
        ledge = self._ledge_y()
        top = self._clamp_y(self.metrics.work_top + 36)
        bottom = max(top, ledge - 48.0)
        return top, bottom

    def _face_toward(self, target_x: float) -> None:
        center = self.x + self.sprite_w * 0.5
        slack = self.sprite_w * 0.15  # turning around is a real move now: not for a cursor wobbling over the cat
        if target_x < center - slack:
            self.facing = "left"
        elif target_x > center + slack:
            self.facing = "right"

    def _face_for_dx(self, dx: float) -> None:
        """Face horizontally according to displacement delta, ignoring sprite center offset."""
        if dx < -0.5:
            self.facing = "left"
        elif dx > 0.5:
            self.facing = "right"

    @property
    def airborne(self) -> bool:
        """Held by the user, falling or hopping."""
        return self._dragging or self._override_kind in ("fall", "taskbar_hop")

    @property
    def _busy(self) -> bool:
        """Where a reaction pose would not fit. A cat still getting up for a leap has time for one."""
        return self._auto_phase in _BUSY_PHASES or (self._auto_phase in _LEAP_PHASES and not self._held)

    @property
    def reacting(self) -> bool:
        """Answering a click or a hover."""
        return self._override_kind in ("click", "hover")

    def _set_anim(self, anim: str) -> None:
        if self.anim != anim:
            self.anim = anim
            self._anim_time = 0.0
            self.frame_idx = 0
            self._jump_frame = None
            self.bubble_text = None
            self._bubble_timer = 0.0
            # Icons sit around the head of the pose that emitted them, so they leave with it (or never show up).
            self.particles = [p for p in self.particles if p.life < p.max_life]
            for p in self.particles:
                p.life = min(p.life, 0.30)

    def _set_bubble(self, text: str | None, duration: float) -> None:
        if text is None:
            return
        self.bubble_text = text
        self._bubble_timer = max(0.2, duration)

    def _emit_particles(
        self,
        specs: tuple[tuple[str, float, float, float, float, float, str | None], ...],
    ) -> None:
        left = self.facing == "left"
        margin = 0.14 * self.sprite_w  # keeps a whole icon on screen when the cat is against the border
        for kind, rx, ry, vx, vy, max_life, text in specs:
            x = self.sprite_w * (1.0 - rx if left else rx)
            self.particles.append(
                Particle(
                    kind=kind,
                    x=max(margin - self.x, min(self.metrics.screen_w - margin - self.x, x)),
                    y=self.sprite_h * ry,
                    vx=-vx if left else vx,
                    vy=vy,
                    life=max_life,
                    max_life=max_life,
                    text=text,
                )
            )

    def _spawn_interaction_vfx(self, interaction: str) -> None:
        bubble, duration, specs = _INTERACTION_SPECS[interaction]
        self._set_bubble(bubble, duration)
        self._emit_particles(specs)

    def _spawn_zzz(self) -> None:
        self._emit_particles((("zzz", 0.80, 0.80, 6.0, -14.0, 1.9, "zzz"),))

    def update_metrics(self, metrics: ScreenMetrics, sprite_w: int, sprite_h: int) -> None:
        """Update screen bounds and sprite size, keeping the cat clamped and grounded."""
        was_on_ledge = self._is_on_ledge() and not self._dragging
        self.metrics = metrics
        self.sprite_w = max(1, int(sprite_w))
        self.sprite_h = max(1, int(sprite_h))
        if was_on_ledge:
            self.y = self._floor_y_for_x(self.x) if self._on_icon_perch else self._ledge_y()
        elif self._window is not None:
            self.y = float(self._window[2] - self._ground_px())
        self._clamp_pos()

    def set_mode(self, mode: str) -> None:
        """Switch roaming mode between 'roam_all' and 'taskbar_only'."""
        if mode not in VALID_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {VALID_MODES}")
        self.mode = mode
        if (
            mode == "taskbar_only"
        ):
            self._edge_was_desktop = False
            self._desktop_steps_left = 0
            if not self.stationary and not self._dragging and self._window is None:
                if not self._is_on_ledge():
                    self._start_fall()
                elif (
                    self._auto_phase.startswith("desktop_")
                    or self._auto_phase in ("jump_to_desktop", "jump_to_taskbar")
                ):
                    self.y = self._ledge_y()
                    self._enter_taskbar_sit(duration=1.1)

    def set_summoned(self, summoned: bool) -> None:
        """Update whether the cat is currently summoned above normal windows."""
        self.summoned = bool(summoned)

    def set_stationary(self, stationary: bool) -> None:
        """Enable or disable 'Ficar Parado' mode, locking (x, y) in place."""
        new_val = bool(stationary)
        if new_val == self.stationary:
            return
        self.stationary = new_val
        if self.stationary:
            # Cancel any autonomous locomotion or fall immediately without altering (x, y).
            if self._override_kind == "click" and self.anim == "click_happy_hop":
                self.y = self._clamp_y(self._hop_base_y)
                self._override_kind = None
                self._override_timer = 0.0
            elif self._override_kind == "fall":
                self._override_kind = None
                self._fall_vy = 0.0
                self._dizzy = False
            self._window = None
            self._come_out()
            self._move_start_x = self.x
            self._move_start_y = self.y
            self._move_target_x = self.x
            self._move_target_y = self.y
            self._climb_target_y = self.y
            self._clamp_pos()
            if not self._dragging and self._override_kind is None:
                self._enter_stationary_pose(initial=True)
        else:
            if not self._dragging:
                if self.mode == "taskbar_only":
                    self._edge_was_desktop = False
                    self._desktop_steps_left = 0
                    floor_here = self._floor_y_for_x(self.x)
                    if self.y < floor_here - 3.0:
                        self._start_fall()
                    else:
                        if self._override_kind != "click":
                            self._override_kind = None
                            self._override_timer = 0.0
                        self.y = floor_here
                        self._on_icon_perch = self._icon_zone_overlap_top(self.x) is not None
                        if self._override_kind is None:
                            self._enter_taskbar_sit(duration=1.1)
                elif self._override_kind is None:
                    if self._is_on_ledge():
                        self._enter_taskbar_sit(duration=1.1)
                    else:
                        self._desktop_steps_left = max(2, self._desktop_steps_left)
                        self._pick_next_desktop_phase()

    def on_summon(self, target_x: int | None = None, target_y: int | None = None) -> None:
        """Bring the cat to a welcoming pose and clamp/move inside screen bounds."""
        self.summoned = True
        self._come_out()
        self._off_wall = False
        if self._override_kind == "click" and self.anim == "click_happy_hop":
            self.y = self._clamp_y(self._hop_base_y)
        if target_x is not None or target_y is not None:
            self._window = None
        if target_x is not None:
            self.x = float(target_x)
        if target_y is not None:
            self.y = float(target_y)
        self._clamp_pos()

        self._dragging = self._dizzy = False
        self._fall_vy = 0.0
        self._on_icon_perch = (
            self._icon_zone_overlap_top(self.x) is not None
            and abs(self.y - self._floor_y_for_x(self.x)) <= 6.0
        )
        self._override_kind = "click"
        self._override_timer = _INTERACTION_SPECS["click_meow"][1]
        self._hop_base_y = self.y
        self._hop_duration = self._override_timer
        self._set_anim("click_meow")
        self._set_bubble("Oi! Me chamou?", 1.8)
        self._emit_particles(_INTERACTION_SPECS["click_meow"][2] + (("heart", 0.88, 0.70, 5.0, -9.0, 1.35, None),))
        grounded = self._window is not None or self.y >= self._floor_y_for_x(self.x) - 3.0
        if self.mode == "taskbar_only" and not self.stationary and not grounded:
            self._start_fall()  # called in the middle of a leap: answers on the way down
            self._set_bubble("Oi! Me chamou?", 1.8)

    def _come_out(self) -> None:
        """Called while hiding behind the screen edge: _clamp_pos may bring the cat back at once."""
        if self._auto_phase in _OFFSCREEN_PHASES:
            self._auto_phase = "taskbar_sit"

    def update_cursor(self, x: int, y: int) -> None:
        """Where the pointer is, which a bored cat may hunt."""
        if math.dist(self._mouse, (x, y)) > 3.0:
            self._mouse, self._mouse_still = (x, y), 0.0

    @property
    def typing(self) -> bool:
        return self._caret is not None and self._caret_steps >= TYPING_STEPS and self._caret_still < TYPING_RESTS_SEC

    def update_caret(self, caret: Caret | None) -> None:
        """Where the text cursor is. One that keeps moving is someone typing; a cat resting over it moves at once."""
        if caret != self._caret:
            same_window = caret is not None and self._caret is not None and caret[3] == self._caret[3]
            in_a_row = same_window and (self.typing or self._caret_still < TYPING_STEP_SEC)
            self._caret_steps = self._caret_steps + 1 if in_a_row else 0
            self._caret, self._caret_still = caret, 0.0
        resting = self._override_kind is None and not self._dragging and not self.stationary
        if resting and self._auto_phase not in _BUSY_PHASES | _LEAP_PHASES | _LINEAR_MOVE_PHASES and self._hides_caret():
            self._phase_timer = 0.0

    def _hides_caret(self) -> bool:
        """Whether the cat, drawn above the windows, covers the place where someone is typing."""
        if not (self.summoned and self.typing):
            return False
        x, top, bottom, _ = self._caret
        beside = abs(x - (self.x + 0.5 * self.sprite_w)) < self.sprite_w
        return beside and self.y < bottom and top < self.y + self._ground_px()

    def _typing_spot(self) -> tuple[float, Ledge | None]:
        """Sprite x, and window or floor, to keep someone typing company from without covering what they write."""
        x, _, bottom, hwnd = self._caret
        centred = x - 0.5 * self.sprite_w

        def near(bounds: tuple[float, float]) -> float:
            wanted = max(centred - TYPING_NEAR * self.sprite_w, min(centred + TYPING_NEAR * self.sprite_w, self.x))
            return max(bounds[0], min(bounds[1], wanted))

        # The top edge of the window being written in never covers its text.
        tops = [(near(b), s) for s in self._ledges if s[3] == hwnd and (b := self._ledge_x_bounds(s))[0] < b[1]]
        if tops:
            return min(tops, key=lambda spot: abs(spot[0] - centred))
        floor = self._work_x_bounds()
        if not self.summoned or bottom < self._ledge_y() - 0.5 * self.sprite_h:  # behind the windows, or well below the line
            return near(floor), None
        corners = [c for c in floor if abs(c - centred) >= TYPING_CLEAR * self.sprite_w]
        return min(corners or [max(floor, key=lambda c: abs(c - centred))], key=lambda c: abs(c - self.x)), None

    def _join_typing(self) -> None:
        """Next step towards ``_typing_spot``, or a quiet rest once there: no bubbles, toys or hunting."""
        x, window = self._typing_spot()
        on_floor = self._window is None and self._is_on_ledge()
        if window is not None and window != self._window:
            left, right = self._landing_x(window)
            if left < right:
                self._start_jump_to_desktop((max(left, min(right, x)), window))
                return
            if not on_floor:
                self._start_jump_to_taskbar()
                return
            window = None  # out of reach: walk up to it first
        if window is None and not on_floor:
            self._start_jump_to_taskbar()
        elif abs(x - self.x) > 0.5 * self.sprite_w:
            walk, speed = ("desktop_walk", DESKTOP_WALK_SPEED) if window else ("taskbar_walk", TASKBAR_WALK_SPEED)
            self._start_linear_move(walk, "walk", x, self.y, speed)
        else:
            rest = self._rng.choice(("idle_sit", "taskbar_rest", "idle_look_around"))
            self._enter_pose("desktop_sit" if window else "taskbar_rest", rest, self._rng.uniform(3.0, 5.0))

    def _hurry(self) -> None:
        """Something came up: a resting cat gets to it at once and a strolling one stops; a leap or climb ends first."""
        if self._dragging or self._override_kind is not None or self._auto_phase in _BUSY_PHASES | _LEAP_PHASES:
            return
        if self._auto_phase in _LINEAR_MOVE_PHASES:
            if self._is_on_ledge():
                self._enter_taskbar_sit(0.0)
            else:
                self._enter_pose("desktop_sit", "idle_sit", 0.0)
        self._phase_timer = 0.0

    def set_laser(self, on: bool) -> None:
        self.laser = bool(on)
        if self.laser:
            self._hurry()

    def tell(self, kind: str, text: str) -> None:
        """Say ``text`` to the user as soon as the cat is free: "dia" (yawning), "festa" or "pausa"."""
        self._news.append((kind, text))
        if self.anim == "sleep":
            self._hurry()

    def _tell_news(self) -> None:
        kind, text = self._news.pop(0)
        phase = "stationary_idle" if self.stationary else "taskbar_sit" if self._is_on_ledge() else "desktop_sit"
        if kind == "dia":
            self._enter_pose(phase, "wake_yawn", ANIM_FRAME_COUNTS["wake_yawn"] / MASTER_FPS)
        else:
            self._enter_pose(phase, "click_meow", NEWS_SEC)
            self._emit_particles(_PARTY if kind == "festa" else _INTERACTION_SPECS["click_meow"][2])
        self._set_bubble(text, self._phase_duration)
        self.telling = text

    def _mouth_x(self, side: str) -> float:
        """Mouth of a cat eating, in px from the left of the sprite."""
        x = MOUTH["eat"][0][0]
        return self.sprite_w * (x if side == "right" else 1.0 - x)

    def _bowl_x(self, side: str) -> float:
        ahead = BOWL_AHEAD * self.sprite_w
        return self._mouth_x(side) + (ahead if side == "right" else -ahead)

    def _prop_floor(self, x: float) -> float:
        """Floor line at ``x``, on top of the taskbar icons if they are there."""
        return self._floor_y_for_x(x - 0.5 * self.sprite_w) + self._ground_px()

    def offer_food(self) -> None:
        """Put a full bowl a few steps from the cat, on the side with more room."""
        side = 1.0 if self.x < 0.5 * self._max_x() else -1.0
        x = self._clamp_x(self.x + side * 0.9 * self.sprite_w) + self._bowl_x("right" if side > 0.0 else "left")
        self.prop = Prop("bowl", x, self._prop_floor(x))
        self._errand = True
        self._hurry()

    def throw_ball(self, x: float, y: float) -> None:
        """Toss the ball from (x, y) to the side with more room, for the cat to fetch."""
        if self.prop is not None and self.prop.carried:
            return
        side = 1.0 if x < 0.5 * self.metrics.screen_w else -1.0
        speed = side * self._rng.uniform(0.35, 0.6) * self.metrics.screen_w
        y = min(float(y), self._prop_floor(x) - 1.0)
        self.prop = Prop("ball", float(x), y, vx=speed, vy=-450.0, home_x=self._clamp_x(x - 0.5 * self.sprite_w))
        self._errand = True
        self._hurry()

    def drop_ball(self) -> None:
        """Startled or picked up with the ball in the mouth: it falls, and the cat goes for it again."""
        if self.prop is not None:
            self.prop.carried, self.prop.vx, self.prop.vy = False, 0.0, 0.0

    def _step_prop(self, dt: float, hold: bool) -> None:
        prop = self.prop
        if prop is None:
            return
        if prop.left is not None:
            prop.left -= dt
            if prop.left <= 0.0:
                self.prop = None
                return
        if prop.carried:
            return
        floor = self._prop_floor(prop.x)
        if prop.kind == "bowl":
            prop.y = floor
            if self._auto_phase == "eat_food" and self._override_kind is None and not (hold or self._dragging):
                prop.full = max(0.0, prop.full - dt / EAT_SEC)
                prop.x = self.x + self._bowl_x(self.facing)  # the cat may change size while eating
            return
        if self._auto_phase == "ball_pick" and prop.vx == 0.0 and self._phase_timer < BALL_GRAB_SEC and not self._dragging:
            prop.y = floor - BALL_GRAB_LIFT * self.sprite_h * (1.0 - max(0.0, self._phase_timer) / BALL_GRAB_SEC)
            return
        radius = 0.5 * PROP_WIDTH["bolinha"] * self.sprite_w
        prop.x += prop.vx * dt
        prop.angle = (prop.angle + math.degrees(prop.vx * dt / radius)) % 360.0
        wall = max(radius, 0.1 * self.sprite_w)  # from any closer the cat's nose would leave the screen
        inside = max(wall, min(self.metrics.screen_w - wall, prop.x))
        if inside != prop.x:
            prop.x, prop.vx = inside, -BALL_WALL_BOUNCE * prop.vx
        prop.vy += JUMP_GRAVITY * dt
        prop.y += prop.vy * dt
        if prop.y >= floor:
            prop.y = floor
            if prop.vy > 200.0:
                prop.bounces += 1
                prop.vx, prop.vy = 0.85 * prop.vx, -BALL_BOUNCE * prop.vy
            else:
                prop.vy = 0.0
                prop.vx *= math.exp(-dt / BALL_ROLL_SEC)
                if abs(prop.vx) < 20.0:
                    prop.vx = 0.0

    def _run_errand(self) -> None:
        """Next step towards the bowl or the ball."""
        prop = self.prop
        if prop is None:
            self._errand = False
            self._enter_taskbar_sit()
            return
        if self._window is not None or not self._is_on_ledge():
            self._start_jump_to_taskbar()
            return
        self._settle_on_floor()
        if prop.vx or prop.y < self._prop_floor(prop.x) - 1.0:  # still bouncing: crouch and wait
            ahead = prop.x + 0.6 * prop.vx  # it may be flying past the cat
            self._face_for_dx(ahead - self.x - 0.5 * self.sprite_w)
            self._enter_pose("ball_watch", "hunt_wiggle", ANIM_FRAME_COUNTS["hunt_wiggle"] / MASTER_FPS)
            return
        at = self._bowl_x if prop.kind == "bowl" else self._mouth_x
        spots = [(prop.x - at(side), side) for side in ("right", "left")]
        fits = [spot for spot in spots if self._clamp_wall_x(spot[0]) == spot[0]]
        x, self._prop_side = min(fits or spots, key=lambda spot: abs(spot[0] - self.x))
        if abs(x - self.x) <= 2.0:
            self._reach_prop()
        elif prop.kind == "ball":
            self._start_linear_move("prop_approach", "trot_run", x, self.y, TROT_RUN_SPEED * 1.5)
        else:
            self._start_linear_move("prop_approach", "walk", x, self.y, TASKBAR_WALK_SPEED)

    def _reach_prop(self) -> None:
        prop = self.prop
        mouth = self.x + self._mouth_x(self._prop_side)
        if prop is None or prop.vx or abs(prop.x - mouth) > 0.05 * self.sprite_w:  # thrown again on the way
            self._run_errand()
            return
        self.facing = self._prop_side
        if prop.kind == "bowl":
            self._enter_pose("eat_food", "eat", prop.full * EAT_SEC, bubble="Nhami!")
        else:
            self._enter_pose("ball_pick", "eat", ANIM_FRAME_COUNTS["eat"] / MASTER_FPS)

    def _finish_errand(self, stays: float) -> None:
        self._errand = False
        if self.prop is not None:
            self.prop.left = stays

    def _chase_laser(self) -> None:
        """Hunt the red dot wherever it goes; while it rests, sit and stare at it."""
        dx = self._mouse[0] - (self.x + 0.5 * self.sprite_w)
        if self._window is not None or not self._is_on_ledge():
            self._start_jump_to_taskbar()
            return
        self._settle_on_floor()
        high = self.y + self._ground_px() - self._mouse[1] > HUNT_HIGH * self.sprite_h
        short = 0.0 if high else 0.75  # it stops right under a dot it cannot reach, and a leap away from one it can
        if abs(dx) > (short + 0.5) * self.sprite_w:
            x = self._clamp_x(self._mouse[0] - math.copysign(short * self.sprite_w, dx) - 0.5 * self.sprite_w)
            self._start_linear_move("laser_run", "trot_run", x, self.y, TROT_RUN_SPEED * 1.5)
        elif self._mouse_still < PREY_RESTS_SEC:
            self._face_for_dx(dx)
            self._enter_pose("taskbar_hunt", "hunt_wiggle", 0.4)
        else:
            self._face_toward(self._mouse[0])
            self._enter_taskbar_sit(0.4)

    def _prey_dx(self) -> float | None:
        """Sideways distance to the pointer, if a leap from the floor can reach it."""
        dx = self._mouse[0] - (self.x + 0.5 * self.sprite_w)
        up = self.y + self._ground_px() - self._mouse[1]
        in_reach = HUNT_NEAR * self.sprite_w <= abs(dx) <= HUNT_FAR * self.sprite_w and -20.0 <= up <= HUNT_HIGH * self.sprite_h
        return dx if in_reach else None

    def _pounce(self) -> None:
        """Leap out of the stalking crouch to come down with the paws on the pointer, or as near as it can if it got away."""
        ahead = 1.0 if self.facing == "right" else -1.0
        centre = self.x + 0.5 * self.sprite_w
        reach = max(0.22, min(HUNT_FAR, ahead * (self._mouse[0] - centre) / self.sprite_w))  # never backwards
        self._move_start_x, self._move_start_y = self.x, self.y
        self._move_target_x = self._clamp_x(centre + self.sprite_w * (ahead * (reach - 0.22) - 0.5))
        self._move_target_y = self._floor_y_for_x(self._move_target_x)
        up = self.y + self._ground_px() - self._mouse[1]
        clear = max(30.0, min(260.0, up - 0.35 * self.sprite_h))
        self._jump_plan = _plan_jump(self.y, self._move_target_y, clear)
        self._auto_phase = "pounce"
        self._phase_duration = _jump_total_sec(self._jump_plan)
        self._phase_timer = self._phase_duration - JUMP_CROUCH_SEC  # transitions.py plays hunt_pounce_in for the crouch
        self._set_anim("jump")
        self._jump_frame = _jump_frame_at(1.0)

    def _land_pounce(self) -> None:
        self.x, self.y = self._move_target_x, self._move_target_y
        paws = self.x + self.sprite_w * (0.72 if self.facing == "right" else 0.28)
        up = self.y + self._ground_px() - self._mouse[1]
        caught = abs(self._mouse[0] - paws) <= 0.35 * self.sprite_w and up <= HUNT_HIGH * self.sprite_h
        self._enter_taskbar_sit(1.3)
        self._set_bubble("Peguei!" if caught else "Quase...", 1.2)
        if caught:
            self._emit_particles(_KNEAD_HEARTS)

    def on_hover_enter(self, mouse_x: int, mouse_y: int) -> str:
        """Face cursor and trigger a non-repeating hover reaction when off cooldown."""
        self.on_hover_move(mouse_x, mouse_y)
        if (
            self._dragging
            or self._hover_cooldown > 0.0
            or self._errand  # food and toys come first
            or self.laser
            or self._override_kind in ("click", "fall", "taskbar_hop")
            or self._busy  # hanging on the screen edge, where a reaction pose would be cut
        ):
            return self._last_hover_kind

        self._face_toward(float(mouse_x))
        chosen = self._hover_bag.next()
        self._last_hover_kind = chosen
        self._hover_cooldown = HOVER_COOLDOWN_SEC
        _, duration, _ = _INTERACTION_SPECS[chosen]
        self._override_kind = "hover"
        self._override_timer = duration
        self._set_anim(chosen)
        self._spawn_interaction_vfx(chosen)
        return chosen

    def on_hover_move(self, mouse_x: int, mouse_y: int) -> None:
        """Watch the cursor while hovered, when the cat has nothing better to do."""
        if self.anim in ("idle_sit", "idle_look_around"):  # a cat that is doing something will not stop just to turn
            self._face_toward(float(mouse_x))

    def on_click(self, mouse_x: int, mouse_y: int) -> str:
        """Immediately trigger a shuffled non-repeating click interaction."""
        answering = self._override_kind == "click" and (self._held or self.y < self._hop_base_y - 3.0)
        if answering or self._busy or self._override_kind in ("fall", "taskbar_hop"):  # on its way to a pose, or off the floor
            return self._click_bag._last or CLICK_INTERACTIONS[0]
        self._face_toward(float(mouse_x))
        chosen = self._click_bag.next()
        _, duration, _ = _INTERACTION_SPECS[chosen]

        if self._override_kind == "click" and self.anim == "click_happy_hop":
            self.y = self._clamp_y(self._hop_base_y)

        self._dragging = False
        self._override_kind = "click"
        self._override_timer = duration
        self._hop_base_y = self.y
        self._hop_duration = duration
        self._set_anim(chosen)
        self._spawn_interaction_vfx(chosen)
        return chosen

    def on_drag_start(self, mouse_x: int, mouse_y: int) -> None:
        """Take the cat by the scruff: from standing (drag_lift frame 0), whatever it was doing."""
        self._dragging = True
        self._off_wall = False
        self._window = None
        self._auto_phase = "taskbar_sit"
        self._fall_vy = 0.0
        self._override_kind = None
        self._override_timer = 0.0
        self.bubble_text = None
        self._bubble_timer = 0.0
        self.lift = self._hang = 0.0
        self._cursor = self._cursor_was = (float(mouse_x), float(mouse_y))
        self._hand_v = (0.0, 0.0)
        self._shakes, self._shake_side, self._dizzy = 0.0, 0.0, False
        sx, sy = self._scruff(0.0)
        self._grab = (mouse_x - self.x - sx, mouse_y - self.y - sy)
        self._scruff_at = (self.x + sx, self.y + sy)
        self._set_anim("drag_lift")

    def on_drag_move(self, x: int, y: int) -> None:
        """The cat follows the pointer on the next tick (_hold_up)."""
        if not self._dragging:
            self.on_drag_start(x, y)
        self._cursor = (float(x), float(y))

    def _scruff(self, lift: float) -> tuple[float, float]:
        """Scruff in sprite px at drag_lift progress ``lift``, mirrored facing left."""
        f = lift * (len(DRAG_LIFT_PIVOTS) - 1)
        i = min(int(f), len(DRAG_LIFT_PIVOTS) - 2)
        (x0, y0), (x1, y1) = DRAG_LIFT_PIVOTS[i : i + 2]
        x = _lerp(x0, x1, f - i)
        return self.sprite_w * (x if self.facing == "right" else 1.0 - x), self.sprite_h * _lerp(y0, y1, f - i)

    def _held_body(self, lift: float) -> tuple[float, float]:
        """First and last column of the visible body in sprite px at drag_lift progress ``lift``, mirrored facing left."""
        f = lift * (len(DRAG_LIFT_VISIBLE_X) - 1)
        i = min(int(f), len(DRAG_LIFT_VISIBLE_X) - 2)
        left, right = (_lerp(a, b, f - i) for a, b in zip(*DRAG_LIFT_VISIBLE_X[i : i + 2]))
        if self.facing == "left":
            left, right = 1.0 - right, 1.0 - left
        return left * self.sprite_w, right * self.sprite_w

    def _grip(self, lift: float) -> tuple[float, float]:
        """Sprite px under the cursor: the scruff plus what is left of the grab offset, gone once hanging."""
        sx, sy = self._scruff(lift)
        return sx + self._grab[0] * (1.0 - lift), sy + self._grab[1] * (1.0 - lift)

    def _lift_target(self, below: float) -> float:
        """Lift that holds the cursor ``below`` px under the top of a sprite standing on the floor; 1 if above it."""
        n = len(DRAG_LIFT_PIVOTS) - 1
        held = [self._grip(i / n)[1] for i in range(n + 1)]
        for i in range(n):
            if held[i + 1] <= below:
                return (i + max(0.0, min(1.0, (held[i] - below) / max(1e-9, held[i] - held[i + 1])))) / n
        return 1.0

    def _feel_hand(self, dt: float) -> None:
        """How fast the hand moves, for throwing the cat, and how often it turns back, for shaking it dizzy."""
        (ox, oy), (cx, cy) = self._cursor_was, self._cursor
        self._cursor_was = self._cursor
        if dt <= 0.0:
            return
        keep = math.exp(-dt / HAND_SMOOTH_SEC)
        vx, vy = self._hand_v
        self._hand_v = vx, vy = _lerp((cx - ox) / dt, vx, keep), _lerp((cy - oy) / dt, vy, keep)
        self._shakes = max(0.0, self._shakes - SHAKES_FORGOTTEN_PER_SEC * dt)
        side = math.copysign(1.0, vx)
        if abs(vx) >= SHAKE_SPEED and side != self._shake_side:
            self._shakes += self._shake_side != 0.0
            self._shake_side = side
        if self._shakes >= SHAKES_TO_DIZZY and not self._dizzy:
            self._dizzy = True
            self._emit_particles(_DIZZY_STARS)

    def _hold_up(self, dt: float) -> None:
        """Lifted by the cursor: the sprite stays on the floor until the paws leave it, then hangs and swings."""
        self._feel_hand(dt)
        mx, my = self._cursor
        floor = self._floor_y_for_x(self._leap_x(mx - self._grip(self.lift)[0]))
        target = self._lift_target(my - floor)
        hanging = self.lift >= 1.0 and target >= 1.0
        self._hang = max(0.0, min(1.0, self._hang + (dt if hanging else -dt) / HANG_FADE_SEC))
        if self._hang > 0.0:
            target = 1.0  # the legs come back to the plain hang (drag_lift's last frame) before the paws reach down
        self.lift += max(-dt / LIFT_SEC, min(dt / LIFT_SEC, target - self.lift))
        hx, hy = self._grip(self.lift)
        left, right = self._held_body(self.lift)
        self.x = max(-left, min(self.metrics.screen_w - right, mx - hx))  # the body, not its transparent margin, stops at the edge
        self.y = self._clamp_y(min(floor, my - hy))
        self.pivot = self._scruff(self.lift)
        self._swing(dt, (self.x + self.pivot[0], self.y + self.pivot[1]))
        self.tilt = math.degrees(self._swing_angle) * self._hang

        if self.lift < 1.0:
            self._set_anim("drag_lift")
            self.frame_idx = round(self.lift * (ANIM_FRAME_COUNTS["drag_lift"] - 1))
            return
        self._set_anim("dragged")
        self._anim_time += dt
        sway = 0.03 * math.sin(2.1 * self._anim_time)  # a held cat never freezes
        lag = max(-1.0, min(1.0, (self._legs - self._swing_angle + sway) * LEG_LAG_GAIN * self._hang))
        mid = ANIM_FRAME_COUNTS["dragged"] // 2
        self.frame_idx = round(mid + mid * (lag if self.facing == "right" else -lag))

    def _swing(self, dt: float, scruff: tuple[float, float]) -> None:
        """Body as a pendulum under the scruff (position-based, so cursor jerks cannot blow it up); legs trail it."""
        (ax, ay), (px, py) = self._scruff_at, scruff
        self._scruff_at = scruff
        (hx, hy), (cx, cy) = DRAG_LIFT_PIVOTS[-1], HANG_CENTRE_OF_MASS
        # A body hanging from one end swings like a point mass 4/3 as far as its centre of mass (uniform rod).
        length = 4.0 / 3.0 * math.hypot((cx - hx) * self.sprite_w, (cy - hy) * self.sprite_h)
        if self._hang <= 0.0:  # a paw may be on the floor: hangs straight and still
            self._bob, self._bob_v, self._legs, self._legs_v = (px, py + length), (0.0, 0.0), 0.0, 0.0
            self._swing_angle = 0.0
            return
        # The screen edge is a wall for the paws too: the closer it is, the less they swing that way.
        left, right = self._held_body(1.0)
        reach = (FLOOR_Y_RATIO - hy) * self.sprite_h
        low = -math.asin(max(0.0, min(1.0, (self.x + left) / reach)))
        high = math.asin(max(0.0, min(1.0, (self.metrics.screen_w - self.x - right) / reach)))
        steps = math.ceil(dt * 240.0)  # short steps keep long frames stable too
        for k in range(1, steps + 1):
            h = dt / steps
            qx, qy = ax + (px - ax) * k / steps, ay + (py - ay) * k / steps
            (bx, by), (vx, vy) = self._bob, self._bob_v
            angle = math.atan2(bx + vx * h - qx, by + (vy + JUMP_GRAVITY * h) * h - qy)
            self._swing_angle = angle = max(-SWING_MAX, low, min(SWING_MAX, high, angle))
            nx, ny = qx + length * math.sin(angle), qy + length * math.cos(angle)
            keep = 1.0 - SWING_DAMPING * h
            self._bob, self._bob_v = (nx, ny), ((nx - bx) / h * keep, (ny - by) / h * keep)
            self._legs_v += (LEG_SPRING * (angle - self._legs) - LEG_DAMPING * self._legs_v) * h
            legs = self._legs + self._legs_v * h
            self._legs = max(low, min(high, legs))
            if self._legs != legs:
                self._legs_v = 0.0

    def _start_fall(self) -> None:
        """Initiate a straight-down gravity fall onto whatever is below at current X."""
        self._window = None
        self._override_kind = "fall"
        self._override_timer = 0.0
        self._edge_was_desktop = False
        self._on_icon_perch = False
        self._move_start_x = self.x
        self._move_start_y = self.y
        self._move_target_x = self.x
        self._move_target_y = self._floor_y_for_x(self.x)
        self._fall_vx, self._fall_vy = 0.0, max(80.0, self._fall_vy)
        self._land_left = 0.0
        self._land_phase = 4.5 + self._fall_vy / FALL_SPEED_MAX
        self._set_anim("jump")

    def _throw(self, vx: float, vy: float) -> None:
        """Give a cat that has just started falling the speed of the hand that let it go."""
        self._fall_vx = max(-THROW_MAX_X, min(THROW_MAX_X, vx))
        self._fall_vy = max(-THROW_MAX_UP, min(FALL_SPEED_MAX, vy))
        self._land_phase = 4.5 + self._fall_vy / FALL_SPEED_MAX
        if math.hypot(vx, vy) >= THROW_SPEED and self._try_twist():
            self._face_for_dx(self._fall_vx)

    def _try_twist(self) -> bool:
        """Tumble upside down, if there is time left in the air to turn over and land on the paws."""
        drop, vy = max(0.0, self._support(self.x)[0] - self.y), self._fall_vy
        if self.anim != "jump" or (math.sqrt(vy * vy + 2.0 * JUMP_GRAVITY * drop) - vy) / JUMP_GRAVITY < TWIST_SEC:
            return False
        self._set_anim("fall_twist")
        return True

    def _fly(self, dt: float) -> None:
        """Sideways part of a fall: stopped by the screen edge, the side of the taskbar icons or the end of a window."""
        x = self.x + self._fall_vx * dt
        wall = self._leap_x(x)
        step = self._support(wall)[0] - self.y
        landed = self._land_left > 0.0
        if step < -2.0 or (landed and step > 2.0):
            self._fall_vx = 0.0
            return
        # A wider pose than the last one eases off the edge.
        reach = max(160.0, abs(self._fall_vx), OFF_WALL_RATE * abs(wall - self.x) if self._off_wall else 0.0) * dt
        self.x += max(-reach, min(reach, wall - self.x))
        if (x - wall) * self._fall_vx <= 0.0:  # not against the edge, or on its way out of there
            return
        hit, self._fall_vx = abs(self._fall_vx), 0.0 if landed else -WALL_BOUNCE * self._fall_vx
        if hit >= BONK_SPEED and not landed:
            self._dizzy = self._dizzy or hit >= BONK_DIZZY_SPEED
            self._try_twist()
            self._set_bubble("Pof!", 0.8)
            self._emit_particles(_DIZZY_STARS)

    def _fall(self, dt: float) -> None:
        """Fall, or fly if thrown, onto the floor; then a cushioned landing before sitting down."""
        self._fly(dt)
        ledge, window = self._support(self._stand_x())
        if self._land_left > 0.0 and ledge > self.y + 2.0:
            self._land_left = 0.0  # what it landed on is gone
        if self._land_left > 0.0:
            self._fall_vx *= math.exp(-dt / SLIDE_SEC)
            self.y, self._window = ledge, window
            self._land_left -= dt
            self._jump_frame = _jump_frame_at(_lerp(8.0, self._land_phase, max(0.0, self._land_left) / JUMP_LAND_SEC))
            if self._land_left <= 0.0:
                self._override_kind = None
                self._on_icon_perch = self._icon_zone_overlap_top(self._stand_x()) is not None
                self._enter_floor_rest(1.3)
            return
        if self.anim == "fall_twist" and self.frame_idx >= ANIM_FRAME_COUNTS["fall_twist"] - 1:
            self._set_anim("jump")
            self._land_phase = 5.0  # jump frame 90, the pose the twist ends in
        self._fall_vy = min(FALL_SPEED_MAX, self._fall_vy + JUMP_GRAVITY * dt)
        self.y += self._fall_vy * dt
        if self.y < self._clamp_y(self.y):  # thrown against the top of the screen
            self.y, self._fall_vy = self._clamp_y(self.y), max(0.0, self._fall_vy)
        nose_down = 4.5 + self._fall_vy / FALL_SPEED_MAX  # as it speeds up
        self._land_phase += max(-8.0 * dt, min(8.0 * dt, nose_down - self._land_phase))
        if self.y >= ledge:
            self.y, self._window = ledge, window
            self._fall_vy = 0.0
            self._land_left = JUMP_LAND_SEC
            self._set_anim("jump")
        self._jump_frame = _jump_frame_at(self._land_phase)

    def _start_taskbar_hop(self, target_y: float, going_up: bool) -> None:
        """Hop onto or down from taskbar icon zones; while walking, leap forward in a parabola."""
        dx = 0.0
        if not self.stationary and self._auto_phase in _LINEAR_MOVE_PHASES:
            remaining = self._move_target_x - self.x
            dx = math.copysign(min(abs(remaining), self.sprite_w * 0.35), remaining)
        self._hop_start_x = self.x
        self._hop_target_x = self._clamp_wall_x(self.x + dx)
        if dx:
            target_y = self._floor_y_for_x(self._hop_target_x)
            going_up = self._icon_zone_overlap_top(self._hop_target_x) is not None
        self._override_kind = "taskbar_hop"
        self._jump_plan = _plan_jump(self.y, float(target_y), 18.0 if target_y < self.y - 1.0 else 10.0)
        self._hop_duration = _jump_total_sec(self._jump_plan)
        self._override_timer = self._hop_duration
        self._hop_target_y = float(target_y)
        self._on_icon_perch = going_up
        self._hop_resume_anim = self.anim if self.anim != "jump" else "idle_sit"
        self._set_anim("jump")

    def on_drag_end(self) -> None:
        """Release the cat: park in place when stationary, otherwise fall onto floor."""
        if not self._dragging:
            return
        self._dragging = False
        self._off_wall = True
        self._clamp_pos()

        if self.stationary:
            self._on_icon_perch = self._icon_zone_overlap_top(self.x) is not None and abs(self.y - self._floor_y_for_x(self.x)) <= 6.0
            if self._dizzy:
                self._enter_dizzy()
            else:
                self._enter_stationary_pose(initial=True)
            return

        x = self._stand_x()
        self.y = min(self.y, self._floor_y_for_x(x))
        ledge, window = self._support(x)
        if ledge - self.y <= 3.0 and math.hypot(*self._hand_v) < THROW_SPEED:
            self.y, self._window = ledge, window
            self._on_icon_perch = self._icon_zone_overlap_top(x) is not None
            self._enter_floor_rest(1.2)
            return

        self._start_fall()
        self._throw(*self._hand_v)

    def _enter_pose(
        self,
        phase: str,
        anim: str,
        duration: float,
        bubble: str | None = None,
    ) -> None:
        self._auto_phase = phase
        self._phase_duration = duration
        self._phase_timer = duration
        if anim == "sleep":
            self._sleep_zzz_timer = 0.2
        self._set_anim(anim)
        if bubble is not None:
            self._set_bubble(bubble, min(1.8, duration))

    def _enter_stationary_pose(self, initial: bool = False) -> None:
        anim = "idle_sit" if initial and self.anim not in SEATED_ANIMATIONS else self._stationary_bag.next()
        if self._news:
            self._tell_news()
            return
        duration = self._rng.uniform(1.8, 3.0)
        if self.night and not initial and self._rng.random() < NIGHT_NAP_CHANCE:
            anim, duration = "sleep", self._rng.uniform(*NIGHT_NAP_SEC)
        bubble: str | None = None
        if anim == "taskbar_rest" and self._rng.random() < 0.45:
            bubble = "Aconchego~"
        elif anim == "loaf_knead":
            bubble = "Pãozinho~"
        self._enter_pose(
            phase="stationary_idle",
            anim=anim,
            duration=duration,
            bubble=bubble,
        )
        if anim == "loaf_knead":
            self._emit_particles(_KNEAD_HEARTS)

    def _enter_taskbar_sit(self, duration: float | None = None) -> None:
        self._settle_on_floor()
        dur = duration if duration is not None else self._rng.uniform(1.2, 2.0)
        self._enter_pose("taskbar_sit", "idle_sit", dur)

    def _enter_floor_rest(self, duration: float) -> None:
        """Back on the paws after being held: sit down, or stagger first if dizzy."""
        if self._window is not None:
            self._desktop_steps_left = self._rng.randint(3, 6)
        if self._dizzy:
            self._enter_dizzy()
        elif self._window is not None:
            self._enter_pose("desktop_sit", "idle_sit", duration)
        else:
            self._enter_taskbar_sit(duration)

    def _enter_dizzy(self) -> None:
        self._dizzy = False
        phase = "stationary_idle" if self.stationary else "desktop_dizzy" if self._window else "taskbar_dizzy"
        if phase == "taskbar_dizzy":
            self._settle_on_floor()
        self._enter_pose(phase, "dizzy", DIZZY_SEC, bubble="Tô tonto...")
        self._emit_particles(_DIZZY_STARS)

    def _start_linear_move(
        self,
        phase: str,
        anim: str,
        target_x: float,
        target_y: float,
        speed: float,
    ) -> None:
        self._move_start_x = self.x
        self._move_start_y = self.y
        self._move_target_x = self._clamp_wall_x(target_x)
        self._move_target_y = self._clamp_y(target_y)
        dx, dy = self._move_target_x - self._move_start_x, self._move_target_y - self._move_start_y
        dist = math.hypot(dx, dy)
        # Whole cycles plus the closing step, so every walk ends with all four paws planted.
        count, closing = ANIM_FRAME_COUNTS[anim], TRANSITION_FRAME_COUNTS[f"{anim}_out"]
        per_frame = _CYCLE_LENGTH[anim] * self.sprite_w / count
        self._gait_total = max(1, round((dist / per_frame - closing) / count)) * count + closing
        self.gait = (0.0, self._gait_total)
        stride = self._gait_total * per_frame  # ground those steps really cover
        if dist > 0.0 and not phase.endswith("_approach"):  # only a screen edge has to be reached exactly
            self._move_target_x = self._clamp_x(self._move_start_x + dx * stride / dist)
            self._move_target_y = self._clamp_y(self._move_start_y + dy * stride / dist)
        self._face_for_dx(dx)
        self._auto_phase = phase
        self._phase_duration = max(dist, stride * 0.6) / max(1.0, speed)
        self._phase_timer = self._phase_duration
        self._set_anim(anim)

    def _start_taskbar_walk(self) -> None:
        left, right = self._work_x_bounds()
        span = max(80.0, right - left)
        offset = self._rng.uniform(0.18 * span, 0.42 * span)
        direction = -1.0 if self.x > (left + right) * 0.5 else 1.0
        if self._rng.random() < 0.35:
            direction *= -1.0
        target_x = self._clamp_x(max(left, min(right, self.x + direction * offset)))
        if abs(target_x - self.x) < 40.0:
            target_x = right if self.x - left < right - self.x else left
        if target_x in (left, right):  # a walk into the wall goes all the way and reacts to it
            self._start_edge_react(side="left" if target_x == left else "right")
            return
        self._settle_on_floor()
        self._start_linear_move("taskbar_walk", "walk", target_x, self.y, TASKBAR_WALK_SPEED)

    def _pick_edge_side(self) -> str:
        max_x = float(self._max_x())
        if max_x <= 0.0:
            return "left"
        if self.x <= max_x * 0.45:
            return "left"
        if self.x >= max_x * 0.55:
            return "right"
        return self._rng.choice(("left", "right"))

    def _start_edge_peek(self, on_desktop: bool = False) -> None:
        if self.mode == "taskbar_only":
            on_desktop = False
        self._edge_side = self._pick_edge_side()
        self._edge_was_desktop = on_desktop
        edge_x = self._wall_x("edge_peek")
        if not on_desktop:
            self._settle_on_floor()
        self._edge_return_y = target_y = self.y
        if abs(self.x - edge_x) <= 4.0:
            self.x = edge_x
            self._enter_edge_peek_pose()
            return
        speed = DESKTOP_WALK_SPEED if on_desktop else TASKBAR_WALK_SPEED
        self._start_linear_move("edge_peek_approach", "walk", edge_x, target_y, speed)

    def _enter_edge_peek_pose(self) -> None:
        self.facing = "left" if self._edge_side == "left" else "right"
        self._auto_phase = "edge_peek"
        self._phase_duration = self._rng.uniform(1.3, 1.8)
        self._phase_timer = self._phase_duration
        self._set_anim("edge_peek")
        self._set_bubble("Psiu~", 1.5)

    def _start_corner_stretch(self) -> None:
        self._edge_side = self._pick_edge_side()
        corner_x = self._wall_x("corner_stretch", facing_wall=False)
        self._settle_on_floor()
        if abs(self.x - corner_x) <= 4.0:
            self.x = corner_x
            self._enter_corner_stretch_pose()
            return
        self._start_linear_move("corner_approach", "walk", corner_x, self.y, TASKBAR_WALK_SPEED)

    def _enter_corner_stretch_pose(self) -> None:
        self.facing = "right" if self._edge_side == "left" else "left"
        self._auto_phase = "corner_stretch"
        self._phase_duration = self._rng.uniform(1.4, 2.0)
        self._phase_timer = self._phase_duration
        self._set_anim("corner_stretch")
        self._set_bubble("Que cantinho bom~", 1.7)

    def _start_edge_react(self, on_desktop: bool = False, side: str | None = None) -> None:
        if self.mode == "taskbar_only":
            on_desktop = False
        self._edge_side = side or self._pick_edge_side()
        self._edge_was_desktop = on_desktop
        border_x = self._wall_x("edge_react")
        if not on_desktop:
            self._settle_on_floor()
        self._edge_return_y = target_y = self.y
        if abs(self.x - border_x) <= 4.0:
            self.x = border_x
            self._enter_edge_react_pose()
            return
        speed = DESKTOP_WALK_SPEED if on_desktop else TASKBAR_WALK_SPEED
        self._start_linear_move("edge_react_approach", "walk", border_x, target_y, speed)

    def _enter_edge_react_pose(self) -> None:
        self._edge_side = "left" if self.x <= self._max_x() * 0.5 else "right"
        self.facing = "left" if self._edge_side == "left" else "right"
        self._auto_phase = "edge_react"
        self._phase_duration = self._rng.uniform(1.3, 1.8)
        self._phase_timer = self._phase_duration
        self._set_anim("edge_react")
        self._set_bubble(self._rng.choice(("Fim da tela!", "Opa, acabou?")), 1.5)
        self._emit_particles((("question", 0.94, 0.52, 2.0, -8.5, 1.15, None),))

    def _walk_back_inward(self, phase: str, on_desktop: bool) -> None:
        if self.mode == "taskbar_only":
            on_desktop = False
        inward = self._rng.uniform(90.0, 180.0)
        if self._edge_side == "left":
            target_x = self._clamp_x(self.x + inward)
        else:
            target_x = self._clamp_x(self.x - inward)
        if self._edge_was_desktop and self.mode == "roam_all":
            target_y = self._clamp_y(self._edge_return_y)
        else:
            target_y = self._floor_y_for_x(self.x)
        speed = DESKTOP_WALK_SPEED if on_desktop else TASKBAR_WALK_SPEED
        self._start_linear_move(phase, "walk", target_x, target_y, speed)

    def _start_scratch_edge(self, on_desktop: bool = False) -> None:
        if self.mode == "taskbar_only":
            on_desktop = False
        self._edge_side = self._pick_edge_side()
        self._edge_was_desktop = on_desktop
        edge_x = self._wall_x("scratch_edge")
        if not on_desktop:
            self._settle_on_floor()
        self._edge_return_y = target_y = self.y
        if abs(self.x - edge_x) <= 4.0:
            self.x = edge_x
            self._enter_scratch_edge_pose()
            return
        speed = DESKTOP_WALK_SPEED if on_desktop else TASKBAR_WALK_SPEED
        self._start_linear_move("scratch_edge_approach", "walk", edge_x, target_y, speed)

    def _enter_scratch_edge_pose(self) -> None:
        self._edge_side = "left" if self.x <= self._max_x() * 0.5 else "right"
        self.facing = "left" if self._edge_side == "left" else "right"
        self._auto_phase = "scratch_edge"
        self._phase_duration = self._rng.uniform(1.4, 2.0)
        self._phase_timer = self._phase_duration
        self._set_anim("scratch_edge")
        self._set_bubble("Arranha, arranha~", 1.6)
        self._emit_particles(  # gouges stay where the claws hit the wall
            (
                ("swish", 0.88, 0.46, 0.0, 0.0, 1.10, None),
                ("swish", 0.86, 0.66, 0.0, 0.0, 1.35, None),
            )
        )

    def _start_edge_hide(self) -> None:
        """Walk off the screen, to peek back in from behind its edge."""
        self._edge_side = self._pick_edge_side()
        self._edge_was_desktop = False
        self._settle_on_floor()
        self._auto_phase = "edge_hide_approach"  # lets the walk leave the screen
        off = -self.sprite_w if self._edge_side == "left" else self.metrics.screen_w
        self._start_linear_move("edge_hide_approach", "walk", off, self.y, TASKBAR_WALK_SPEED)

    def _enter_edge_hide_pose(self) -> None:
        self.facing = "right" if self._edge_side == "left" else "left"
        self._enter_pose("edge_hide", "edge_hide", self._rng.randint(1, 2) * ANIM_FRAME_COUNTS["edge_hide"] / MASTER_FPS, bubble="Psiu...")

    def _peek_x(self, elapsed: float) -> float:
        """Sprite x while peeking: the head slides out from behind the screen edge, and back in before the pose ends."""
        out = max(0.0, min(1.0, elapsed / PEEK_SLIDE_SEC, (self._phase_duration - elapsed) / PEEK_SLIDE_SEC))
        hidden = _lerp(0.88, EDGE_HIDE_HEAD_X, out * out * (3.0 - 2.0 * out)) * self.sprite_w
        return -hidden if self._edge_side == "left" else self.metrics.screen_w - self.sprite_w + hidden

    def _enter_play_yarn(self, on_desktop: bool = False) -> None:
        if self.mode == "taskbar_only":
            on_desktop = False
        if not on_desktop:
            self._settle_on_floor()
        phase = "desktop_play_yarn" if on_desktop else "taskbar_play_yarn"
        self._enter_pose(
            phase,
            "play_yarn",
            self._rng.uniform(1.6, 2.3),
            bubble="Novelo!",
        )
        self._emit_particles(
            (
                ("sparkle", 0.34, 0.62, -6.0, -9.0, 1.10, None),
                ("heart", 0.92, 0.62, 5.5, -9.5, 1.25, None),
            )
        )

    def _enter_chase_butterfly(self, on_desktop: bool = False) -> None:
        if self.mode == "taskbar_only":
            on_desktop = False
        if not on_desktop:
            self._settle_on_floor()
        phase = "desktop_chase_butterfly" if on_desktop else "taskbar_chase_butterfly"
        self._enter_pose(
            phase,
            "chase_butterfly",
            self._rng.uniform(1.5, 2.2),
            bubble="Pega!",
        )
        self._emit_particles(
            (
                ("sparkle", 0.34, 0.54, -6.5, -10.0, 1.05, None),
                ("sparkle", 0.90, 0.64, 6.5, -10.5, 1.15, None),
            )
        )

    def _enter_loaf_knead(self, on_desktop: bool = False) -> None:
        if self.mode == "taskbar_only" and self._window is None:
            on_desktop = False
        if not on_desktop:
            self._settle_on_floor()
        phase = "desktop_loaf_knead" if on_desktop else "taskbar_loaf_knead"
        self._enter_pose(
            phase,
            "loaf_knead",
            self._rng.uniform(1.7, 2.5),
            bubble="Pãozinho~",
        )
        self._emit_particles(_KNEAD_HEARTS)

    def _start_jump_to_desktop(self, goal: tuple[float, Ledge] | None = None) -> None:
        """Leap to ``goal`` (sprite x and window), or else somewhere at random."""
        left, right = self._work_x_bounds()
        top, bottom = self._desktop_y_bounds()
        tx = self._rng.uniform(left + 20.0, max(left + 20.0, right - 20.0))
        ty = self._rng.uniform(top, bottom)
        roomy = self._roomy_windows()
        aim = bool(roomy) and (self.mode == "taskbar_only" or self._rng.random() < WINDOW_CHANCE)
        self._leap_window = self._rng.choice(roomy) if aim else None
        if self._leap_window is not None:
            tx, ty = self._rng.uniform(*self._landing_x(self._leap_window)), self._leap_window[2] - self._ground_px()
        if goal is not None:
            tx, self._leap_window = goal
            ty = self._leap_window[2] - self._ground_px()
        self._move_start_x = self.x
        self._move_start_y = self.y
        self._move_target_x = self._clamp_x(tx)
        self._move_target_y = self._clamp_y(ty)
        self._jump_plan = _plan_jump(self.y, self._move_target_y, self._rng.uniform(30.0, 60.0))
        self._on_icon_perch = False
        self._face_for_dx(self._move_target_x - self._move_start_x)
        self._auto_phase = "jump_to_desktop"
        self._phase_duration = _jump_total_sec(self._jump_plan)
        self._phase_timer = self._phase_duration
        self._desktop_steps_left = self._rng.randint(4, 6)
        self._set_anim("jump")

    def _go_for_a_window(self) -> bool:
        """Leap at an open window in reach, or else walk up to the closest one; False if none has room for the cat."""
        if self._roomy_windows():
            self._start_jump_to_desktop()
            return True
        spots = [max(left, min(right, self.x)) for left, right in map(self._ledge_x_bounds, self._ledges) if left < right]
        if not spots:
            return False
        self._settle_on_floor()
        x = min(spots, key=lambda spot: abs(spot - self.x))
        self._start_linear_move("taskbar_walk", "walk", x, self.y, TASKBAR_WALK_SPEED)  # it may leap once there
        return True

    def _start_jump_to_taskbar(self) -> None:
        if self.mode == "taskbar_only" and self._window is None:
            self._start_fall()
            return
        left, right = self._work_x_bounds()
        tx = self._clamp_x(max(left, min(right, self.x + self._rng.uniform(-160.0, 160.0))))
        ty = self._floor_y_for_x(tx)
        self._move_start_x = self.x
        self._move_start_y = self.y
        self._move_target_x = tx
        self._move_target_y = ty
        self._jump_plan = _plan_jump(self.y, ty, 30.0)
        self._face_for_dx(self._move_target_x - self._move_start_x)
        self._auto_phase = "jump_to_taskbar"
        self._phase_duration = _jump_total_sec(self._jump_plan)
        self._phase_timer = self._phase_duration
        self._set_anim("jump")

    def _pick_desktop_target(self, max_dist: float | None = None) -> tuple[float, float]:
        left, right = self._work_x_bounds()
        top, bottom = self._desktop_y_bounds()
        tx = self._clamp_x(self._rng.uniform(left, right))
        ty = self._clamp_y(self._rng.uniform(top, bottom))
        dx = tx - self.x
        dy = ty - self.y
        dist = math.hypot(dx, dy)
        if dist < 48.0:
            tx = right if self.x < (left + right) * 0.5 else left
            dx = tx - self.x
            dy = ty - self.y
            dist = math.hypot(dx, dy)
        if max_dist is not None and dist > max_dist and dist > 0.0:
            scale = max_dist / dist
            tx = self._clamp_x(self.x + dx * scale)
            ty = self._clamp_y(self.y + dy * scale)
        return tx, ty

    def _pick_next_desktop_phase(self) -> None:
        if self.stationary:
            self._enter_stationary_pose(initial=True)
            return
        if self._errand:
            self._run_errand()
            return
        if self._news:
            self._tell_news()
            return
        if self.laser:
            self._chase_laser()
            return
        if self.typing:
            self._join_typing()
            return
        if self._desktop_steps_left <= 0 or (self.mode == "taskbar_only" and self._window is None):
            self._start_jump_to_taskbar()
            return

        self._desktop_steps_left -= 1
        if self._window is not None:
            self._pick_window_phase(self._window)
            return
        action = self._desktop_action_bag.next()

        if action in ("desktop_walk", "desktop_trot"):
            trot = action == "desktop_trot"
            tx, ty = self._pick_desktop_target(max_dist=MAX_TROT_DISTANCE if trot else None)
            left, right = self._work_x_bounds()
            if tx in (left, right):  # a walk into the wall goes all the way and reacts to it
                self._start_edge_react(on_desktop=True, side="left" if tx == left else "right")
            elif trot:
                self._start_linear_move("desktop_trot", "trot_run", tx, ty, TROT_RUN_SPEED)
            else:
                self._start_linear_move("desktop_walk", "walk", tx, ty, DESKTOP_WALK_SPEED)
        elif action == "desktop_climb":
            self._edge_side = "left" if self.x < self.metrics.screen_w * 0.5 else "right"
            edge_x = self._wall_x("climb_edge_in")
            self._start_linear_move("desktop_climb_approach", "walk", edge_x, self.y, DESKTOP_WALK_SPEED)
        elif action == "edge_peek":
            self._start_edge_peek(on_desktop=True)
        elif action == "edge_react":
            self._start_edge_react(on_desktop=True)
        elif action == "scratch_edge":
            self._start_scratch_edge(on_desktop=True)
        elif action == "play_yarn":
            self._enter_play_yarn(on_desktop=True)
        elif action == "chase_butterfly":
            self._enter_chase_butterfly(on_desktop=True)
        elif action == "loaf_knead":
            self._enter_loaf_knead(on_desktop=True)
        else:
            self._enter_pose(
                phase="desktop_sit",
                anim="idle_look_around",
                duration=self._rng.uniform(1.1, 1.7),
            )

    def _pick_window_phase(self, window: Ledge) -> None:
        """Something to do on top of an open window: stroll to its other end, or rest."""
        ends = self._ledge_x_bounds(window)
        far = max(ends, key=lambda end: abs(end - self.x))
        if abs(far - self.x) > 0.5 * self.sprite_w and self._rng.random() < 0.5:
            near = self.x + math.copysign(0.5 * self.sprite_w, far - self.x)
            self._start_linear_move("desktop_walk", "walk", self._rng.uniform(near, far), self.y, DESKTOP_WALK_SPEED)
            return
        rest = self._rng.choice(("idle_look_around", "taskbar_rest", "groom", "loaf_knead"))
        if rest == "loaf_knead":
            self._enter_loaf_knead(on_desktop=True)
        else:
            self._enter_pose("desktop_sit", rest, self._rng.uniform(1.6, 3.0))

    def _hang_y(self) -> float:
        return self.metrics.work_top - HANG_TOP_GRIP_Y * self.sprite_h

    def _enter_hang_top(self) -> None:
        self.x, self.y = self._wall_x("hang_top_in"), self._hang_y()
        loops = self._rng.randint(1, 3)
        self._enter_pose("desktop_hang_top", "hang_top", loops * ANIM_FRAME_COUNTS["hang_top"] / MASTER_FPS, bubble="Olha eu aqui!")

    def _enter_desktop_climb(self) -> None:
        top, bottom = self._desktop_y_bounds()
        self.facing = self._edge_side
        self._move_start_y = self.y
        self._to_the_top = self._rng.random() < HANG_CHANCE
        self._climb_target_y = self._hang_y() if self._to_the_top else self._clamp_y(self._rng.uniform(top, bottom))
        self._auto_phase = "desktop_climb"
        self._phase_duration = max(0.7, abs(self._climb_target_y - self.y) / CLIMB_SPEED)
        self._phase_timer = self._phase_duration
        self._set_anim("climb_edge")

    def _pick_taskbar_idle_or_action(self) -> None:
        if self.stationary:
            self._enter_stationary_pose()
            return

        if self.x != self._clamp_x(self.x):  # still against the wall after a reaction: first make room for what comes next
            self._edge_side = "left" if self.x < 0.0 else "right"
            self._edge_was_desktop = False
            self._walk_back_inward("edge_react_return", False)
            return

        if self._errand:
            self._run_errand()
            return
        if self._news:
            self._tell_news()
            return
        if self.laser:
            self._chase_laser()
            return
        if self.typing:
            self._join_typing()
            return
        if self.night and self._rng.random() < NIGHT_NAP_CHANCE:
            self._enter_pose("taskbar_sleep", "sleep", self._rng.uniform(*NIGHT_NAP_SEC))
            return

        prey = self._prey_dx() if self._mouse_still < PREY_RESTS_SEC and self._hunt_cooldown <= 0.0 else None
        if prey is not None and self._rng.random() < HUNT_CHANCE:
            self._hunt_cooldown = HUNT_COOLDOWN_SEC
            self._face_for_dx(prey)
            loops = self._rng.randint(1, 2)
            self._enter_pose("taskbar_hunt", "hunt_wiggle", loops * ANIM_FRAME_COUNTS["hunt_wiggle"] / MASTER_FPS)
            return

        if self.mode == "taskbar_only" and self._ledges and self._rng.random() < LEAP_CHANCE and self._go_for_a_window():
            return

        if self._rng.random() < 0.55:
            action = self._taskbar_action_bag.next()
            if action == "jump_to_desktop" and not self._can_leap():
                action = self._taskbar_action_bag.next()
            if action == "jump_to_desktop" and self._can_leap():
                self._start_jump_to_desktop()
                return
            if action == "edge_peek":
                self._start_edge_peek(on_desktop=False)
                return
            if action == "corner_stretch":
                self._start_corner_stretch()
                return
            if action == "edge_react":
                self._start_edge_react(on_desktop=False)
                return
            if action == "scratch_edge":
                self._start_scratch_edge(on_desktop=False)
                return
            if action == "play_yarn":
                self._enter_play_yarn(on_desktop=False)
                return
            if action == "chase_butterfly":
                self._enter_chase_butterfly(on_desktop=False)
                return
            if action == "edge_hide":
                self._start_edge_hide()
                return
            if action == "box_sit":
                loops = self._rng.randint(2, 4)
                self._enter_pose("taskbar_box", "box_sit", loops * ANIM_FRAME_COUNTS["box_sit"] / MASTER_FPS, bubble="Caixa!")
                return
            self._start_taskbar_walk()
            return

        idle_choice = self._taskbar_idle_bag.next()
        if idle_choice == "taskbar_sit":
            self._enter_taskbar_sit()
        elif idle_choice == "idle_look_around":
            self._enter_pose(
                "idle_look_around",
                "idle_look_around",
                self._rng.uniform(1.2, 1.9),
            )
        elif idle_choice == "taskbar_rest":
            self._enter_pose(
                "taskbar_rest",
                "taskbar_rest",
                self._rng.uniform(1.6, 2.5),
                bubble="Aconchego~",
            )
        elif idle_choice == "taskbar_groom":
            self._enter_pose(
                "taskbar_groom",
                "groom",
                self._rng.uniform(1.4, 2.2),
            )
        elif idle_choice == "taskbar_loaf_knead":
            self._enter_loaf_knead(on_desktop=False)
        else:
            self._enter_pose(
                "taskbar_sleep",
                "sleep",
                self._rng.uniform(2.0, 3.0),
            )

    def _advance_autonomous_phase(self) -> None:
        if self.stationary:
            self._enter_stationary_pose()
            return

        if self._auto_phase in (
            "taskbar_sit",
            "idle_look_around",
            "taskbar_rest",
            "taskbar_groom",
            "taskbar_loaf_knead",
            "taskbar_stretch",
        ):
            self._pick_taskbar_idle_or_action()
        elif self._auto_phase == "taskbar_sleep":
            self._enter_pose("taskbar_wake", "wake_yawn", ANIM_FRAME_COUNTS["wake_yawn"] / MASTER_FPS, bubble="Uaaah~")
        elif self._auto_phase == "taskbar_wake":
            self._enter_pose("taskbar_stretch", "hover_stretch", ANIM_FRAME_COUNTS["hover_stretch"] / MASTER_FPS)
        elif self._auto_phase == "prop_approach":
            self._reach_prop()
        elif self._auto_phase == "ball_watch":
            self._run_errand()
        elif self._auto_phase == "eat_food":
            self._finish_errand(BOWL_STAYS_SEC)
            self._enter_pose("taskbar_groom", "groom", 3.0 * ANIM_FRAME_COUNTS["groom"] / MASTER_FPS, bubble="Que delícia~")
            self._emit_particles(_KNEAD_HEARTS)
        elif self._auto_phase == "ball_pick":
            if self.prop is None or self.prop.kind != "ball" or self.prop.vx:  # taken from under its nose
                self._run_errand()
                return
            self.prop.carried = True
            self._start_linear_move("ball_return", "trot_run", self.prop.home_x, self.y, TROT_RUN_SPEED)
        elif self._auto_phase == "ball_return":
            if self.prop is not None and self.prop.carried:
                self._enter_pose("ball_drop", "eat", 0.3)
            else:
                self._run_errand()
        elif self._auto_phase == "ball_drop":
            self.drop_ball()
            self._finish_errand(BALL_STAYS_SEC)
            self._enter_taskbar_sit(2.5)
            self._set_bubble("De novo?", 2.0)
        elif self._auto_phase == "taskbar_hunt":
            self._pounce()
        elif self._auto_phase == "pounce":
            self._land_pounce()
        elif self._auto_phase == "edge_hide_approach":
            self._enter_edge_hide_pose()
        elif self._auto_phase == "edge_hide":
            self._walk_back_inward("edge_hide_return", False)
        elif self._auto_phase == "laser_run":
            self._pick_taskbar_idle_or_action()
        elif self._auto_phase == "taskbar_walk":
            if not (self.typing or self._errand or self.laser) and self._can_leap() and self._rng.random() < 0.45:
                self._start_jump_to_desktop()
            else:
                self._enter_taskbar_sit()
        elif self._auto_phase in ("taskbar_play_yarn", "taskbar_chase_butterfly", "taskbar_dizzy", "taskbar_box", "edge_hide_return"):
            self._enter_taskbar_sit()
        elif self._auto_phase == "edge_peek_approach":
            self._enter_edge_peek_pose()
        elif self._auto_phase == "edge_peek":
            self._walk_back_inward("edge_peek_return", self._edge_was_desktop)
        elif self._auto_phase == "edge_peek_return":
            if self._edge_was_desktop and self.mode == "roam_all":
                self._enter_pose("desktop_sit", "idle_sit", self._rng.uniform(0.9, 1.4))
            else:
                self._enter_taskbar_sit()
        elif self._auto_phase == "corner_approach":
            self._enter_corner_stretch_pose()
        elif self._auto_phase == "corner_stretch":
            self._walk_back_inward("edge_peek_return", False)
        elif self._auto_phase == "edge_react_approach":
            self._enter_edge_react_pose()
        elif self._auto_phase == "edge_react":
            self.facing = "right" if self._edge_side == "left" else "left"
            self._walk_back_inward("edge_react_return", self._edge_was_desktop)
        elif self._auto_phase == "edge_react_return":
            if self._edge_was_desktop and self.mode == "roam_all":
                self._pick_next_desktop_phase()
            else:
                self._enter_taskbar_sit()
        elif self._auto_phase == "scratch_edge_approach":
            self._enter_scratch_edge_pose()
        elif self._auto_phase == "scratch_edge":
            self._walk_back_inward("scratch_edge_return", self._edge_was_desktop)
        elif self._auto_phase == "scratch_edge_return":
            if self._edge_was_desktop and self.mode == "roam_all":
                self._pick_next_desktop_phase()
            else:
                self._enter_taskbar_sit()
        elif self._auto_phase == "jump_to_desktop":
            self.x = self._move_target_x
            self.y = self._move_target_y
            aim, self._leap_window = self._leap_window, None
            if aim is not None:
                self._window = next((s for s in self._ledges if s[2:] == aim[2:] and self._is_over(s, self.x)), None)
                if self._window is None:
                    self._start_fall()
                    return
                self.y = float(self._window[2] - self._ground_px())  # the sprite may have changed size on the way
            self._pick_next_desktop_phase()
        elif self._auto_phase == "desktop_climb_approach":
            self._enter_desktop_climb()
        elif self._auto_phase == "desktop_climb" and self._to_the_top:
            self._enter_hang_top()
        elif self._auto_phase == "desktop_hang_top":
            self._start_fall()
        elif self._auto_phase == "desktop_climb":
            # Off the wall first: the next pose (a yarn ball, a butterfly) may not fit this close to the screen edge.
            self._edge_was_desktop, self._edge_return_y = True, self.y
            self._walk_back_inward("edge_react_return", True)
        elif self._auto_phase in (
            "desktop_walk",
            "desktop_trot",
            "desktop_sit",
            "desktop_play_yarn",
            "desktop_chase_butterfly",
            "desktop_loaf_knead",
            "desktop_dizzy",
        ):
            self._pick_next_desktop_phase()
        elif self._auto_phase == "jump_to_taskbar":
            self.x = self._move_target_x
            self.y = self._move_target_y
            self._settle_on_floor()
            if self._rng.random() < 0.45:
                self._enter_pose(
                    "taskbar_rest",
                    "taskbar_rest",
                    self._rng.uniform(1.8, 2.6),
                    bubble="Aconchego~",
                )
            else:
                self._enter_taskbar_sit()

    def _step_autonomous(self, dt: float) -> None:
        if self._auto_phase == "laser_run":
            ahead = self._mouse[0] - (self.x + 0.5 * self.sprite_w)
            if (ahead > 0.0) != (self.facing == "right"):  # the dot went past: do not run on to where it was
                self._phase_timer = 0.0
        if self._phase_timer <= 0.0:
            self._advance_autonomous_phase()
            if self._auto_phase == "pounce":
                return  # takes off once transitions.py has played the crouch

        self._phase_timer -= dt
        linear_progress = 1.0 - max(0.0, self._phase_timer) / max(0.001, self._phase_duration)

        if self.stationary:
            if self.anim == "sleep":
                self._sleep_zzz_timer -= dt
                if self._sleep_zzz_timer <= 0.0:
                    self._sleep_zzz_timer = 1.6
                    self._spawn_zzz()
            return

        prev_x = self.x

        if self._auto_phase in _LINEAR_MOVE_PHASES:
            eased = _ease_cubic_trapezoid(linear_progress)
            self.x = self._move_start_x + (self._move_target_x - self._move_start_x) * eased
            self.gait = (eased * self._gait_total, self._gait_total)
            if self._window is not None:
                self.y = float(self._window[2] - self._ground_px())
            elif self._edge_was_desktop or self._auto_phase in ("desktop_walk", "desktop_trot"):
                self.y = self._move_start_y + (self._move_target_y - self._move_start_y) * eased
        elif self._auto_phase == "desktop_climb":
            eased = _ease_cubic_trapezoid(linear_progress)
            self.y = self._move_start_y + (self._climb_target_y - self._move_start_y) * eased
            # The paws reach the wall as the cat starts climbing and leave it as it stops: it rears up where its nose
            # touched the wall and gets down where it can turn away, so no in-between clip is cut by the screen edge.
            on_wall = min(1.0, linear_progress / EASE_RAMP_FRACTION, (1.0 - linear_progress) / EASE_RAMP_FRACTION)
            away = self._wall_x("hang_top_in") if self._to_the_top else self._wall_x("turn_stand", facing_wall=False)
            foot = self._wall_x("climb_edge_in") if linear_progress < 0.5 else away
            self.x = _lerp(foot, self._wall_x("climb_edge"), on_wall)
        elif self._auto_phase == "edge_hide":
            self.x = self._peek_x(linear_progress * self._phase_duration)
        elif self._auto_phase in ("jump_to_desktop", "jump_to_taskbar", "pounce"):
            u, self.y, self._jump_frame = _jump_sample(linear_progress * self._phase_duration, self._jump_plan)
            self.x = _lerp(self._move_start_x, self._move_target_x, u)
            if u > 0.0:  # until it takes off, the window it stands on may still close or move
                self._window = None
        elif self._auto_phase == "taskbar_sleep":
            self._sleep_zzz_timer -= dt
            if self._sleep_zzz_timer <= 0.0:
                self._sleep_zzz_timer = 1.6
                self._spawn_zzz()

        if self._auto_phase in _HORIZONTAL_LOCOMOTION_PHASES and abs(self.x - prev_x) > 0.05:
            self.facing = "right" if self.x > prev_x else "left"

    def _update_particles(self, dt: float, hold: bool = False) -> None:
        alive: list[Particle] = []
        for p in self.particles:
            if hold and p.life == p.max_life:  # waits, still invisible, for the pose it belongs to
                alive.append(p)
                continue
            p.life -= dt
            if p.life > 0.0:
                p.x += p.vx * dt
                p.y += p.vy * dt
                alive.append(p)
        self.particles = alive

    def _advance_frame(self, dt: float) -> None:
        if self._dragging:  # posed by the cursor, see _hold_up
            return
        if self.anim == "jump" and self._jump_frame is not None:
            self.frame_idx = self._jump_frame
            return
        count = ANIM_FRAME_COUNTS[self.anim]
        if self.anim in GAITS:  # gaits advance with the ground covered, so planted paws never skate
            self.frame_idx = int(self.gait[0]) % count
            return
        self._anim_time += dt
        idx = int(self._anim_time * MASTER_FPS + 0.5)  # nearest frame, so timing jitter cannot repeat or skip one
        self.frame_idx = min(idx, count - 1) if self.anim in _ONE_SHOT_ANIMS else idx % count

    def tick(
        self,
        dt: float,
        hold: bool = False,
    ) -> CatRenderState:
        """Advance simulation by ``dt`` seconds and return the next render snapshot.

        ``hold`` freezes everything but the icons while transitions.py takes the cat to its next pose.
        """
        dt = max(0.0, min(float(dt), 0.25))
        self._hover_cooldown = max(0.0, self._hover_cooldown - dt)
        self._hunt_cooldown = max(0.0, self._hunt_cooldown - dt)
        self._mouse_still += dt
        self._caret_still += dt
        self._step_prop(dt, hold)

        self._update_particles(dt, hold)
        if not self._dragging:
            self.tilt = math.copysign(max(0.0, abs(self.tilt) - TILT_SETTLE_DEG_PER_SEC * dt), self.tilt)
        self._held = hold
        if hold:
            self._anim_time, self.frame_idx = 0.0, self._jump_frame or 0  # it starts once the pose is reached
            self._follow_floor()
            self._make_room(dt)
            self._clamp_pos()
            return self._snapshot()

        if self._bubble_timer > 0.0:
            self._bubble_timer -= dt
            if self._bubble_timer <= 0.0:
                self.bubble_text = None

        if self._dragging:
            self._hold_up(dt)
        elif self._override_kind == "taskbar_hop":
            self._override_timer -= dt
            hop_u, hop_y, self._jump_frame = _jump_sample(self._hop_duration - self._override_timer, self._jump_plan)
            self.x = _lerp(self._hop_start_x, self._hop_target_x, hop_u)
            self.y = self._clamp_y(hop_y)
            if self._override_timer <= 0.0:
                self.x = self._hop_target_x
                self.y = self._clamp_y(self._hop_target_y)
                self._override_kind = None
                self._override_timer = 0.0
                if self.stationary:
                    self._enter_stationary_pose(initial=True)
                elif self._auto_phase in ("desktop_walk", "desktop_trot", "jump_to_desktop", "jump_to_taskbar"):
                    self._enter_taskbar_sit(duration=0.8)
                elif self._auto_phase in _LINEAR_MOVE_PHASES and abs(self._move_target_x - self.x) > 4.0:
                    # Carry on walking from where the leap landed, at the same speed as before.
                    speed = abs(self._move_target_x - self._move_start_x) / max(0.001, self._phase_duration)
                    self._start_linear_move(self._auto_phase, self._hop_resume_anim, self._move_target_x, self.y, speed)
                elif self._auto_phase in _LINEAR_MOVE_PHASES:
                    self._phase_timer = 0.0  # leap reached the walk's end
                else:
                    self._set_anim(self._hop_resume_anim)
        elif self._override_kind == "fall":
            if self.stationary:
                self._override_kind = None
                self._fall_vy = 0.0
                self._enter_stationary_pose(initial=True)
            else:
                self._fall(dt)
        elif self._override_kind in ("hover", "click"):
            if self._override_kind == "click" and self.anim == "click_happy_hop":
                elapsed = max(0.0, self._hop_duration - self._override_timer)
                progress = min(1.0, elapsed / max(0.01, self._hop_duration))
                self.y = self._clamp_y(
                    self._hop_base_y - abs(math.sin(progress * math.pi * 2.0)) * 28.0
                )
            self._override_timer -= dt
            if self._override_timer <= 0.0:
                if self._override_kind == "click" and self.anim == "click_happy_hop":
                    self.y = self._clamp_y(self._hop_base_y)
                self._override_kind = None
                if self.stationary:
                    self._enter_stationary_pose(initial=True)
                elif self.mode == "taskbar_only" and self._window is None:
                    self._edge_was_desktop = False
                    ledge_here = self._floor_y_for_x(self.x)
                    if self.y < ledge_here - 3.0:
                        self._start_fall()
                    else:
                        self._enter_taskbar_sit(duration=1.2)
                elif self._is_on_ledge():
                    self._enter_taskbar_sit(duration=1.2)
                else:
                    self._desktop_steps_left = max(1, self._desktop_steps_left)
                    self._pick_next_desktop_phase()
        else:
            on_window_trip = (
                self._window is not None
                or self._auto_phase == "jump_to_taskbar"
                or (self._auto_phase == "jump_to_desktop" and self._leap_window is not None)
            )
            if self.mode == "taskbar_only" and not self.stationary and not on_window_trip:
                self._edge_was_desktop = False
                ledge_here = self._floor_y_for_x(self.x)
                if self.y < ledge_here - 3.0 and not self._on_icon_perch and self._auto_phase != "pounce":
                    self._start_fall()
                elif (
                    self._auto_phase.startswith("desktop_")
                    or self._auto_phase == "jump_to_desktop"
                ):
                    self.y = ledge_here
                    self._on_icon_perch = self._icon_zone_overlap_top(self.x) is not None
                    self._enter_taskbar_sit(duration=1.1)
                else:
                    self._step_autonomous(dt)
            else:
                self._step_autonomous(dt)

        self._follow_floor()
        self._make_room(dt)
        self._clamp_pos()
        self._advance_frame(dt)

        return self._snapshot()

    def _make_room(self, dt: float) -> None:
        """Set down against the screen edge: step off it while the hanging body opens out. A fall does it in _fly."""
        if not self._off_wall or self._override_kind == "fall":
            return
        margin = VISIBLE_X["jump"][0] * self.sprite_w  # the narrower one, so it may turn round there too
        room = max(-margin, min(self._max_x() + margin, self.x)) - self.x
        self.x += room * min(1.0, OFF_WALL_RATE * dt)
        self._off_wall = abs(room) > 0.5

    def _follow_floor(self) -> None:
        """Hop onto the taskbar icons when they show up underfoot, and back down when they go or the cat leaves them."""
        if (
            not self._dragging
            and not self._off_wall
            and self._override_kind is None
            and not self._edge_was_desktop
            and not self._auto_phase.startswith("desktop_")
            and self._auto_phase not in ("jump_to_desktop", "jump_to_taskbar", "pounce")
        ):
            over_icons = self._icon_zone_overlap_top(self.x) is not None
            desired_y = self._floor_y_for_x(self.x)
            near_floor = abs(self.y - self._ledge_y()) <= 14.0
            if over_icons and (near_floor or self._on_icon_perch) and self.y > desired_y + 6.0:
                self._start_taskbar_hop(desired_y, going_up=True)
            elif self._on_icon_perch and self.y < desired_y - 6.0:
                # Left the zone, or stepped onto a lower one (mini player -> tray): hop down.
                self._start_taskbar_hop(desired_y, going_up=over_icons)
            elif over_icons and self._on_icon_perch and abs(self.y - desired_y) <= 6.0:
                self.y = desired_y

    def _snapshot(self) -> CatRenderState:
        return CatRenderState(
            x=int(round(self.x)),
            y=int(round(self.y)),
            anim=self.anim,
            facing=self.facing,
            frame_idx=self.frame_idx,
            particles=list(self.particles),
            bubble_text=self.bubble_text,
            mode=self.mode,
            stationary=self.stationary,
            summoned=self.summoned,
            tilt_deg=self.tilt,
            pivot=self.pivot,
        )
