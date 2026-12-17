"""Pose library + the 26 desktop-pet animations as pose(t) functions (t in [0, 1), looping)."""

from __future__ import annotations

import hashlib
import json
import math
import os

import rig as R



def rot(v: tuple[float, float], deg: float) -> tuple[float, float]:
    """Rotate an (x, z) vector by a pitch (+ = forward end goes down), matching the rig convention."""
    a = math.radians(deg)
    return (v[0] * math.cos(a) + v[1] * math.sin(a), -v[0] * math.sin(a) + v[1] * math.cos(a))


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1])


def shoulder(p: dict) -> tuple[float, float]:
    """Forward kinematics XZ of shoulder joint matching cat_anatomy.py SPINE_PTS & front_leg."""
    hx, hz, a = p["hips"]
    s = [pt for pt, _ in p["spine"]]
    pos = (hx, hz)
    pos = _add(pos, rot((0.100, 0.006), a + s[0]))
    pos = _add(pos, rot((0.090, 0.000), a + s[0] + s[1]))
    return _add(pos, rot((0.085, -0.024), a + s[0] + s[1] + s[2]))


def hip_joint(p: dict) -> tuple[float, float]:
    """Forward kinematics XZ of hip joint matching cat_anatomy.py HIPS_CENTER & hind_leg."""
    hx, hz, a = p["hips"]
    return _add((hx, hz), rot((-0.070, -0.008), a + p["pelvis"]))


def set_paw(p, leg, x, z, pitch=0.0, y=None, joint=None):
    oy = p["paws"][leg][1] if y is None else y
    p["paws"][leg] = (x, oy, z, pitch)
    if joint is not None:
        p["joints"][leg] = joint


def ease(t: float) -> float:
    return 0.5 - 0.5 * math.cos(math.pi * max(0.0, min(1.0, t)))


def osc(t: float, phase: float = 0.0) -> float:
    return math.sin(2 * math.pi * (t + phase))


def swell(t: float, width: int = 2) -> float:
    """0 -> 1 -> 0 over t in [0, 1], starting and ending at rest; larger width holds the peak longer."""
    return 1.0 - math.cos(math.pi * max(0.0, min(1.0, t))) ** (2 * width)


def soft(x: float, threshold: float, width: float) -> float:
    """Soft step: 0 below the threshold, 1 above, linear over width."""
    return max(0.0, min(1.0, (x - threshold) / width + 0.5))


def blink(t: float, start: float, end: float, ramp: float = 0.05) -> float:
    """Eye openness: closed between start and end, with short lid ramps."""
    return 1.0 - soft(t, start, ramp) * (1.0 - soft(t, end, ramp))


# ---------------------------------------------------------------------------
# Base poses
# ---------------------------------------------------------------------------

def stand(t: float = 0.0) -> dict:
    p = R.rest_pose()
    p["head"] = (3.0, 0.0, 0.0)
    p["neck"] = (-2.0, 0.0, 0.0)
    # Natural relaxed feline tail carriage (gentle downward S-sweep with soft upturned plume)
    p["tail"] = [(-18.0, 0.0), (-8.0, 0.0), (6.0, 0.0), (12.0, 0.0), (10.0, 0.0), (6.0, 0.0)]
    return p


def sit(t: float = 0.0, breathe: float = 0.0) -> dict:
    """Grounded sitting pose calibrated to proportions.json (hocks on floor, hind paws outside forearms)."""
    p = R.rest_pose()
    p["hips"] = (-0.148, 0.118, -46.0)
    p["pelvis"] = 16.0  # -30 deg total pelvis pitch -> rump grounded cleanly
    p["spine"] = [(-4.0 + breathe, 0.0), (10.0, 0.0), (14.0, 0.0)]
    p["neck"] = (6.0, 0.0, 0.0)
    p["head"] = (12.0, -12.0, 0.0)
    sx, sz = shoulder(p)
    for leg, sgn in (("fL", 1), ("fR", -1)):
        set_paw(p, leg, sx + 0.028, 0.012, pitch=0.0, y=0.032 * sgn, joint=(-0.013, 0.0, 0.029))
    hx, hz = hip_joint(p)
    for leg, sgn in (("hL", 1), ("hR", -1)):
        # Hind paws sit flat slightly outside forearms; hock rests cleanly on ground
        set_paw(p, leg, hx + 0.112, 0.014, y=0.056 * sgn, joint=(-0.072, 0.0, 0.004))
    # Tail drops cleanly onto floor and wraps gently around near (-Y) haunch
    p["tail"] = [(34.0, 0.0), (10.0, 34.0), (0.0, 38.0), (-2.0, 34.0), (-2.0, 26.0), (-2.0, 18.0)]
    p["root"] = (0.0, 0.0, 0.0, -28.0)  # turn 3/4 toward viewer
    return p


# ---------------------------------------------------------------------------
# Blending / gait helpers
# ---------------------------------------------------------------------------

def blend(a, b, t: float):
    """Recursive lerp over pose dicts."""
    if isinstance(a, dict):
        return {k: blend(a[k], b[k], t) if k in b else a[k] for k in a} | {k: b[k] for k in b if k not in a}
    if isinstance(a, (list, tuple)):
        out = [blend(x, y, t) for x, y in zip(a, b)]
        return tuple(out) if isinstance(a, tuple) else out
    if isinstance(a, bool) or not isinstance(a, (int, float)):
        return b if t >= 0.5 else a
    return a + (b - a) * t


def keys(t: float, poses: list[dict], loop: bool = True) -> dict:
    """Eased interpolation through key poses spread evenly over t in [0, 1)."""
    n = len(poses) if loop else len(poses) - 1
    x = t * n
    i = min(int(x), n - 1) if not loop else int(x) % len(poses)
    j = (i + 1) % len(poses)
    return blend(poses[i], poses[j], ease(x - int(x)))


def gait(phase: float, stride: float, lift: float, duty: float) -> tuple[float, float, float, float]:
    """Paw offset for one leg: stance slides back on ground, swing arcs forward."""
    phase %= 1.0
    if phase < duty:
        return stride * (0.5 - phase / duty), 0.0, 0.0, 0.0
    u = (phase - duty) / (1.0 - duty)
    sw = math.sin(math.pi * u)
    return stride * (-0.5 + ease(u)), lift * sw, 38.0 * sw, sw


def apply_gait(p: dict, t: float, phases: dict, stride: float, lift: float, duty: float) -> None:
    rest = R.rest_pose()
    for leg, ph in phases.items():
        x, y, z, _ = rest["paws"][leg]
        dx, dz, pitch, sw = gait(t + ph, stride, lift * (1.0 if leg[0] == "f" else 0.85), duty)
        p["paws"][leg] = (x + dx, y, z + dz, pitch)
        jx, jy, jz = rest["joints"][leg]
        if leg[0] == "f":
            p["joints"][leg] = (jx + 0.042 * sw, jy, jz - 0.004 * sw)
        else:
            p["joints"][leg] = (jx - 0.012 * sw, jy, jz + 0.008 * sw)


def tail_wave(base: list[tuple[float, float]], t: float, amp: float, pitch_amp: float = 0.0) -> list[tuple[float, float]]:
    return [(pt + pitch_amp * osc(t, -0.1 * i), yw + amp * osc(t, -0.12 * i) * (0.5 + 0.15 * i)) for i, (pt, yw) in enumerate(base)]


# ---------------------------------------------------------------------------
# More base poses
# ---------------------------------------------------------------------------

def loaf(t: float = 0.0) -> dict:
    """Lying 'sphinx' loaf, turned toward the viewer."""
    p = R.rest_pose()
    p["hips"] = (-0.105, 0.105, 0.0)
    p["spine"] = [(0.0, 0.0), (0.0, 0.0), (-2.0, 0.0)]
    p["neck"] = (-8.0, 0.0, 0.0)
    p["head"] = (10.0, -10.0, 0.0)
    sx, _ = shoulder(p)
    for leg in ("fL", "fR"):
        set_paw(p, leg, sx + 0.105, 0.012, joint=(-0.075, 0.0, 0.004))
    hx, _ = hip_joint(p)
    for leg in ("hL", "hR"):
        set_paw(p, leg, hx + 0.095, 0.014, joint=(-0.075, 0.0, 0.005))
    p["tail"] = [(-36.0, 0.0), (14.0, 28.0), (18.0, 36.0), (5.0, 32.0), (-13.0, 24.0), (-14.0, 16.0)]
    p["root"] = (0.0, 0.0, 0.0, -26.0)
    return p


def crouch(t: float = 0.0) -> dict:
    p = stand()
    p["hips"] = (-0.115, 0.185, 2.0)
    p["neck"] = (8.0, 0.0, 0.0)
    p["head"] = (-6.0, 0.0, 0.0)
    for leg in ("hL", "hR"):
        x, y, z, _ = p["paws"][leg]
        p["paws"][leg] = (x + 0.025, y, z, 0.0)
        p["joints"][leg] = (-0.045, 0.0, 0.032)
    p["tail"] = [(-12.0, 0.0), (-2.0, 0.0), (6.0, 0.0), (8.0, 0.0), (4.0, 0.0), (-4.0, 0.0)]
    return p


# ---------------------------------------------------------------------------
# The 26 animations at 144 fps (frame counts must match sprites.ANIM_FRAME_COUNTS)
# ---------------------------------------------------------------------------

def a_idle_sit(t):
    p = sit(breathe=1.2 * osc(t))
    p["tail"] = p["tail"][:4] + [(-2.0, 26.0 + 12 * osc(t)), (-2.0, 18.0 + 18 * osc(t, -0.1))]
    p["eyes"] = blink(t, 0.45, 0.6)
    return p


def a_idle_look_around(t):
    p = sit(breathe=1.0 * osc(t))
    p["head"] = (14.0 - 4 * osc(t, 0.25), 2.0 + 28.0 * osc(t), 4.0 * osc(t))
    p["neck"] = (6.0, 8.0 * osc(t), 0.0)
    p["ears"] = -0.15
    return p


N_SIT_TR = 72


def a_sit_transition(t):
    return blend(stand(), sit(), ease(t * N_SIT_TR / (N_SIT_TR - 1)))


# Ground covered per cycle is stride / duty; brain._CYCLE_LENGTH must match so the paws do not skate.
WALK_STRIDE, WALK_DUTY = 0.17, 0.58
TROT_STRIDE, TROT_DUTY = 0.20, 0.45


def a_walk(t):
    p = stand()
    apply_gait(p, t, {"hR": 0.0, "fR": 0.25, "hL": 0.5, "fL": 0.75}, WALK_STRIDE, 0.036, WALK_DUTY)
    hx, hz, hp = p["hips"]
    p["hips"] = (hx, hz + 0.004 * math.cos(4 * math.pi * t), hp + 1.2 * osc(t, 0.1))
    p["spine"] = [(0.0, 2.0 * osc(t)), (0.0, -1.5 * osc(t)), (0.0, -1.5 * osc(t))]
    p["head"] = (3.0 - 1.5 * math.cos(4 * math.pi * t), 2.0 * osc(t, 0.25), 0.0)
    p["tail"] = tail_wave(p["tail"], t, 5.0, 2.0)
    p["fur_lag"] = (-0.08 - 0.03 * math.sin(4 * math.pi * t), 0.0, 0.0)
    return p


def a_trot_run(t):
    p = stand()
    apply_gait(p, t, {"hR": 0.0, "fL": 0.0, "hL": 0.5, "fR": 0.5}, TROT_STRIDE, 0.058, TROT_DUTY)
    hx, hz, hp = p["hips"]
    p["hips"] = (hx, hz + 0.006 * math.cos(4 * math.pi * t), hp + 2.0 + 1.5 * osc(t * 2))
    p["neck"] = (8.0, 0.0, 0.0)
    p["head"] = (-2.0 + 2 * osc(2 * t), 0.0, 0.0)
    p["ears"] = 0.25
    p["tail"] = tail_wave([(-6.0, 0.0), (14.0, 0.0), (12.0, 0.0), (-2.0, 0.0), (-12.0, 0.0), (-16.0, 0.0)], t, 4.0, 5.0)
    p["fur_lag"] = (-0.22 - 0.05 * math.sin(4 * math.pi * t), 0.0, -0.04 * math.cos(4 * math.pi * t))
    return p


def a_climb_edge(t):
    """Climbing a vertical edge cleanly above z=0 with alternating reach & pull."""
    p = stand()
    p["hips"] = (-0.06, 0.22, -72.0)
    p["pelvis"] = 8.0
    p["neck"] = (32.0, 0.0, 0.0)
    p["head"] = (18.0, 0.0, 0.0)
    _, sz = shoulder(p)
    wall = 0.155
    for leg, ph in (("fL", 0.0), ("fR", 0.5)):
        ang = 2 * math.pi * ((t + ph) % 1.0)
        set_paw(p, leg, wall + 0.012 * math.cos(ang), sz + 0.02 + 0.065 * math.sin(ang),
                pitch=-78.0, joint=(-0.022, 0.0, -0.025))
    for leg, ph in (("hL", 0.25), ("hR", 0.75)):
        ang = 2 * math.pi * ((t + ph) % 1.0)
        set_paw(p, leg, wall - 0.015, 0.09 + 0.055 * math.sin(ang),
                pitch=-72.0, joint=(-0.045, 0.0, -0.025))
    p["root"] = (0.0, 0.05 + 0.025 * math.sin(2 * math.pi * t), 0.0, 0.0)
    p["tail"] = [(42.0, 0.0), (14.0, 8 * osc(t)), (6.0, 10 * osc(t, -0.1)),
                 (2.0, 6 * osc(t, -0.2)), (0.0, 0.0), (0.0, 0.0)]
    p["ground"] = False
    return p


def _jump_pose(
    rz: float, pitch: float, f_off, h_off, f_pitch: float, h_pitch: float,
    head_pitch: float, fur_lag: tuple[float, float, float],
):
    p = stand()
    p["root"] = (0.0, rz, 0.0, 0.0)
    hx, hz, _ = p["hips"]
    p["hips"] = (hx, hz, pitch)
    p["head"] = (head_pitch, 0.0, 0.0)
    for leg, s in (("fL", 0.0), ("fR", 0.015)):
        x, y, z, _ = p["paws"][leg]
        p["paws"][leg] = (x + f_off[0] + s, y, z + f_off[1], f_pitch)
    for leg, s in (("hL", 0.0), ("hR", -0.015)):
        x, y, z, _ = p["paws"][leg]
        p["paws"][leg] = (x + h_off[0] + s, y, z + h_off[1], h_pitch)
    p["tail"] = [(24.0, 0.0), (-4.0, 0.0), (-6.0, 0.0), (-4.0, 0.0), (0.0, 0.0), (0.0, 0.0)]
    p["ears"] = 0.25
    p["fur_lag"] = fur_lag
    return p


JUMP_KEY_T = (-0.6, 0.0, 0.6, 1.5, 2.5, 3.5, 4.5, 5.5, 6.4, 7.4, 8.0, 8.6)


def _catmull(p: list[dict], ts: tuple[float, ...], x: float) -> dict:
    """Non-uniform Catmull-Rom through 4 poses (Barry-Goldman pyramid of lerps)."""
    def mix(a, b, ta, tb):
        return blend(a, b, (x - ta) / (tb - ta))

    a = [mix(p[k], p[k + 1], ts[k], ts[k + 1]) for k in range(3)]
    b = [mix(a[k], a[k + 1], ts[k], ts[k + 2]) for k in range(2)]
    return mix(b[0], b[1], ts[1], ts[2])


def a_jump(t):
    coil = crouch()
    coil["ears"] = -0.2
    coil["fur_lag"] = (0.0, 0.0, 0.0)
    impact = crouch()
    impact["hips"] = (-0.115, 0.175, 6.0)
    impact["fur_lag"] = (-0.08, 0.0, -0.06)
    land = stand()
    for leg in ("fL", "fR"):
        x, y, z, _ = land["paws"][leg]
        land["paws"][leg] = (x + 0.035, y, z, 0.0)
    land["fur_lag"] = (0.0, 0.0, 0.0)
    seq = [
        coil,                                                                                          # 0: pre-jump crouch
        _jump_pose(0.03, -22.0, (0.10, 0.13), (-0.09, 0.02), -28.0, 40.0, 14.0, (-0.20, 0.0, -0.10)), # 1: takeoff launch
        _jump_pose(0.07, -14.0, (0.11, 0.11), (-0.11, 0.05), -10.0, 35.0,  8.0, (-0.26, 0.0, -0.08)), # 2: ascent
        _jump_pose(0.10,   0.0, (0.10, 0.06), (-0.11, 0.07),  20.0, 30.0,  2.0, (-0.32, 0.0,  0.02)), # 3: apex stretch
        _jump_pose(0.07,  12.0, (0.10, 0.03), (-0.09, 0.10),  15.0, 35.0, -6.0, (-0.26, 0.0,  0.08)), # 4: descent
        _jump_pose(0.03,  16.0, (0.09, 0.01), (-0.03, 0.08),   0.0, 25.0, -8.0, (-0.18, 0.0,  0.10)), # 5: pre-touchdown
        impact,                                                                                        # 6: cushioned landing
        land,                                                                                          # 7: settle
    ]
    # Phase t*8 matches brain._jump_sample: 0-1 crouch, 1-6 flight, 6-8 landing. Key i sits at JUMP_KEY_T[i].
    pts, ts = [stand(), stand(), *seq, stand(), stand()], JUMP_KEY_T
    x = t * 8.0
    i = max(j for j in range(1, len(ts) - 2) if ts[j] <= x)
    return _catmull(pts[i - 1 : i + 3], ts[i - 1 : i + 3], x)


def sleep_curl(t: float = 0.0) -> dict:
    """Cozy floor-curled sleeping pose with face nestled sideways 3/4 toward the app camera."""
    p = R.rest_pose()
    br = osc(t)
    p["hips"] = (-0.110, 0.102 + 0.003 * br, 0.0)
    p["pelvis"] = 0.0
    p["spine"] = [(0.8 * br, 8.0), (1.0 + 0.4 * br, 10.0), (2.0, 8.0)]
    p["neck"] = (38.0, 8.0, 0.0)
    p["head"] = (-22.0, 6.0, 16.0)
    set_paw(p, "fL", 0.248, 0.012, pitch=0.0, y=-0.068, joint=(-0.064, 0.022, 0.005))
    set_paw(p, "fR", 0.212, 0.012, pitch=0.0, y=-0.145, joint=(-0.065, 0.018, 0.005))
    hx, _ = hip_joint(p)
    set_paw(p, "hL", hx + 0.095, 0.014, y=0.044, joint=(-0.075, 0.0, 0.005))
    set_paw(p, "hR", hx + 0.095, 0.014, y=-0.044, joint=(-0.075, 0.0, 0.005))
    p["tail"] = [
        (-42.0, 16.0),
        (24.0, 24.0),
        (34.0, 34.0),
        (-13.0, 38.0),
        (-16.0, 36.0 + 3.0 * br),
        (-14.0, 28.0 + 5.0 * osc(t, -0.1)),
    ]
    p["root"] = (0.0, 0.0, 0.0, -6.0)
    p["ears"] = 0.22
    p["eyes"] = 0.0
    return p


def a_sleep(t):
    return sleep_curl(t)


def a_groom(t):
    p = sit(breathe=0.6 * osc(t))
    sx, _ = shoulder(p)
    lick = osc(t * 2)
    set_paw(p, "fR", sx + 0.078, 0.258 + 0.014 * lick, pitch=-50.0, y=-0.022, joint=(-0.018, 0.0, -0.032))
    p["neck"] = (18.0, 4.0, 0.0)
    p["head"] = (36.0 + 5.0 * lick, 10.0, 8.0)
    p["mouth"] = 0.35 + 0.3 * max(0.0, lick)
    p["eyes"] = 1.0 - soft(lick, -0.2, 0.3)
    return p


def a_dragged(t):
    p = stand()
    sw = osc(t)
    p["hips"] = (-0.01, 0.24, -82.0 + 5 * sw)
    p["pelvis"] = 6.0
    p["neck"] = (42.0, 0.0, 0.0)
    p["head"] = (24.0, 14.0, 6 * sw)
    sx, sz = shoulder(p)
    hx, hz = hip_joint(p)
    for leg in ("fL", "fR"):
        set_paw(p, leg, sx + 0.125 + 0.012 * sw, sz - 0.10, pitch=60.0, joint=(-0.01, 0.0, 0.02))
    for leg in ("hL", "hR"):
        set_paw(p, leg, hx + 0.04 - 0.01 * sw, hz - 0.2, pitch=70.0, joint=(-0.02, 0.0, 0.05))
    p["tail"] = [(48.0, 8 * sw), (8.0, 6 * sw), (4.0, 4 * sw), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)]
    p["ears"] = 0.6
    p["root"] = (0.0, 0.1, 0.0, -10.0)
    p["fur_lag"] = (0.0, -0.10 * math.cos(2 * math.pi * t), 0.0)
    p["ground"] = False
    return p


def a_taskbar_rest(t):
    p = loaf()
    hx, hz, hp = p["hips"]
    p["hips"] = (hx, hz + 0.002 * osc(t), hp)
    p["spine"][0] = (0.8 * osc(t), 0.0)
    p["eyes"] = blink(t, 0.45, 0.65)
    p["tail"] = p["tail"][:4] + [(-13.0, 24.0 + 10 * osc(t)), (-14.0, 16.0 + 16 * osc(t, -0.1))]
    return p


def a_edge_peek(t):
    p = crouch()
    p["hips"] = (-0.115, 0.15, 4.0)
    for leg in ("fL", "fR"):
        x, y, z, _ = p["paws"][leg]
        p["paws"][leg] = (x + 0.03, y, z, 0.0)
        p["joints"][leg] = (0.0, 0.0, 0.04)
    p["neck"] = (8.0, 0.0, 0.0)
    p["head"] = (-8.0, 14.0 * osc(t), 6.0 * osc(t, 0.25))
    p["ears"] = -0.25
    p["tail"] = [(28.0, 0.0), (10.0, 0.0), (6.0, 0.0), (-6.0, 12 * osc(t)), (-12.0, 20 * osc(t, -0.1)), (-8.0, 12 * osc(t, -0.2))]
    return p


def play_bow(amount: float) -> dict:
    p = stand()
    hx, hz, hp = p["hips"]
    p["hips"] = (hx, hz + 0.01 * amount, hp + 16.0 * amount)
    p["spine"] = [(4.0 * amount, 0.0), (6.0 * amount, 0.0), (4.0 * amount, 0.0)]
    for leg in ("fL", "fR"):
        x, y, z, _ = p["paws"][leg]
        p["paws"][leg] = (x + 0.12 * amount, y, z, 0.0)
        p["joints"][leg] = (-0.016 - 0.03 * amount, 0.0, 0.029 - 0.014 * amount)
    p["neck"] = (-2.0 - 20.0 * amount, 0.0, 0.0)
    p["head"] = (3.0 - 5.0 * amount, 0.0, 0.0)
    p["tail"] = [(10.0 * amount, 0.0), (8.0 * amount, 0.0), (2.0, 0.0), (-8.0, 0.0), (-10.0, 0.0), (-12.0, 0.0)]
    p["eyes"] = 1.0 - soft(amount, 0.7, 0.15)
    return p


def a_corner_stretch(t):
    return play_bow(swell(t))


def a_edge_react(t):
    k = swell(t, 3)
    p = stand()
    hx, hz, hp = p["hips"]
    p["hips"] = (hx, hz + 0.008 * k, hp)
    p["spine"] = [(-18.0 * k, 0.0), (14.0 * k, 0.0), (12.0 * k, 0.0)]  # Halloween arch within IK reach
    for leg in ("fL", "fR"):
        x, y, z, _ = p["paws"][leg]
        p["paws"][leg] = (x - 0.025 * k, y, z, 0.0)
        p["joints"][leg] = (-0.010, 0.0, 0.034)
    p["neck"] = (-10.0 * k, 0.0, 0.0)
    p["head"] = (10.0, 22.0 * k, 0.0)
    p["ears"] = 0.9 * k
    p["tail"] = [(48.0 * k, 0.0), (24.0 * k, 0.0), (12.0 * k, 0.0), (-4.0, 0.0), (-12.0, 0.0), (-14.0, 0.0)]
    p["root"] = (0.0, 0.015 * k, 0.0, 0.0)
    return p


def a_scratch_edge(t):
    p = stand()
    p["hips"] = (-0.04, 0.20, -66.0)
    p["pelvis"] = 12.0
    p["neck"] = (34.0, 0.0, 0.0)
    p["head"] = (22.0, 0.0, 0.0)
    wall = 0.205
    for leg, ph in (("fL", 0.0), ("fR", 0.5)):
        ang = 2 * math.pi * ((t + ph) % 1.0)
        set_paw(p, leg, wall + 0.012 * math.sin(ang), 0.40 + 0.048 * math.cos(ang),
                pitch=-75.0, joint=(-0.025, 0.0, -0.020))
    hx, _ = hip_joint(p)
    for leg in ("hL", "hR"):
        set_paw(p, leg, hx + 0.06, 0.014, joint=(-0.04, 0.0, 0.05))
    p["tail"] = [(48.0, 0.0), (10.0, 10 * osc(t)), (4.0, 12 * osc(t, -0.1)), (0.0, 8 * osc(t, -0.2)), (0.0, 0.0), (0.0, 0.0)]
    return p


def a_play_yarn(t):
    p = crouch()
    sw = max(0.0, math.sin(2 * math.pi * t)) ** 1.5
    x, y, z, _ = p["paws"]["fR"]
    p["paws"]["fR"] = (x + 0.085 * sw, y - 0.022 * sw, z + 0.045 * sw, -28.0 * sw)
    p["joints"]["fR"] = (-0.022, 0.0, 0.020)
    p["neck"] = (10.0, 8.0, 0.0)
    p["head"] = (18.0, 14.0, 0.0)
    p["ears"] = -0.2
    yx = 0.235 + 0.035 * math.sin(2 * math.pi * (t - 0.18))
    p["props"] = {"yarn": (yx, -0.055, 0.032, (0.0, (yx - 0.235) / 0.032, 0.0))}
    p["tail"] = tail_wave(p["tail"], t, 14.0)
    return p


def a_chase_butterfly(t):
    p = sit()
    a = 2 * math.pi * t
    bx = 0.30 + 0.05 * math.cos(a)
    by = -0.15 + 0.05 * math.sin(a)
    bz = 0.48 + 0.04 * math.sin(2 * a)
    p["props"] = {"butterfly": (bx, by, bz, (math.radians(55.0), 0.0, 0.5 * math.sin(a)), (1.8, 0.7 + 1.1 * math.cos(8 * math.pi * t) ** 2, 1.8))}
    p["head"] = (-38.0 * (bz - 0.48), 6.0 - 120.0 * (by + 0.15), 0.0)
    p["neck"] = (4.0, 0.0, 0.0)
    swat_u = max(0.0, min(1.0, (t - 0.30) / 0.55))
    swat = swell(swat_u)
    if swat > 1e-3:
        sx, _ = shoulder(p)
        set_paw(p, "fR", sx + 0.028 + 0.080 * swat, 0.012 + 0.265 * swat,
                pitch=-60.0 * swat, y=-0.032 - 0.020 * swat,
                joint=(-0.013 - 0.010 * swat, 0.0, 0.029 - 0.058 * swat))
    p["ears"] = -0.3
    return p


def a_loaf_knead(t):
    p = sit(breathe=0.6 * osc(t))
    sx, _ = shoulder(p)
    for leg, ph in (("fL", 0.0), ("fR", 0.5)):
        up = max(0.0, math.sin(2 * math.pi * (t + ph))) ** 1.5
        set_paw(p, leg, sx + 0.04, 0.012 + 0.035 * up, pitch=-30.0 * up)
    p["eyes"] = 0.0
    p["head"] = (16.0 + 3 * osc(t * 2), -12.0, 0.0)
    return p


def a_hover_purr(t):
    p = sit(breathe=1.0 * osc(t))
    p["eyes"] = 0.0
    p["head"] = (14.0, 6.0, 8.0 * osc(t))
    p["ears"] = 0.1
    p["tail"] = p["tail"][:4] + [(-2.0, 26.0 + 10 * osc(t)), (-2.0, 18.0 + 16 * osc(t, -0.1))]
    return p


def a_hover_curious(t):
    p = sit()
    p["head"] = (12.0, 20.0, 20.0 * osc(t))
    p["ears"] = -0.35
    return p


def a_hover_chase_paw(t):
    p = sit()
    sx, _ = shoulder(p)
    up = math.sin(math.pi * t)
    set_paw(p, "fR", sx + 0.03 + 0.07 * up, 0.012 + 0.25 * up, pitch=-70.0 * up, y=-0.05, joint=(-0.024, 0.0, 0.024 - 0.05 * up))
    p["head"] = (12.0 - 22.0 * up, 10.0, 0.0)
    p["ears"] = -0.3
    return p


def a_hover_stretch(t):
    return play_bow(swell(t))


def a_click_meow(t):
    p = sit()
    m = swell(t * 1.25)
    p["head"] = (14.0 - 22.0 * m, 14.0, 0.0)
    p["mouth"] = m
    p["eyes"] = 1.0
    return p


def a_click_happy_hop(t):
    p = stand()
    h = math.sin(math.pi * t)
    p["root"] = (0.0, 0.07 * h, 0.0, -10.0)
    for leg in R.LEGS:
        x, y, z, _ = p["paws"][leg]
        p["paws"][leg] = (x, y, z + 0.03 * h, 25.0 * h)
    p["tail"] = [(28.0, 0.0), (14.0, 6 * osc(t)), (4.0, 8 * osc(t)), (-6.0, 0.0), (-12.0, 0.0), (-14.0, 0.0)]
    p["ears"] = -0.2
    p["fur_lag"] = (-0.06 * h, 0.0, -0.14 * osc(t))
    return p


def a_click_belly_roll(t):
    k = swell(t)
    r = -125.0 * k
    rad = math.radians(r)
    p = loaf()
    # Exact roll-pivot lift: keeps dorsal back resting at z=+0.005 m and floor ear >= +0.020 m
    rz = 0.065 * (1.0 - math.cos(rad)) + 0.030 * abs(math.sin(rad))
    p["root"] = (0.0, rz, r, -16.0)
    p["neck"] = (-8.0 + 28.0 * k, 10.0 * k, 0.0)
    p["head"] = (10.0 + 18.0 * k, 16.0 * k, -18.0 * k)
    sx, _ = shoulder(p)
    for leg, sgn in (("fL", 1), ("fR", -1)):
        set_paw(p, leg, sx + 0.105 - 0.065 * k, 0.012 + 0.055 * k,
                pitch=65.0 * k, y=0.036 * sgn, joint=(-0.065, 0.0, 0.012))
    hx, _ = hip_joint(p)
    for leg, sgn in (("hL", 1), ("hR", -1)):
        set_paw(p, leg, hx + 0.095 - 0.020 * k, 0.014 + 0.035 * k,
                pitch=35.0 * k, y=0.044 * sgn, joint=(-0.072, 0.0, 0.010))
    p["eyes"] = 1.0 - soft(k, 0.55, 0.15)
    return p


def a_click_holy_blessing(t):
    p = sit()
    p["halo"] = True
    p["eyes"] = 0.0
    up = swell(t)
    sx, _ = shoulder(p)
    set_paw(p, "fR", sx + 0.05 + 0.03 * up, 0.012 + 0.17 * up, pitch=-50.0 * up, y=-0.04, joint=(-0.024, 0.0, 0.024 - 0.04 * up))
    p["head"] = (12.0 - 10.0 * up, 8.0, 0.0)
    return p


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

TEST_POSES = {
    "stand": stand,
    "sit": sit,
    "loaf": loaf,
    "crouch": crouch,
    "sleep": sleep_curl,
    "bow": lambda t: play_bow(1.0),
}

ANIMS: dict[str, tuple[int, callable]] = {
    "idle_sit": (192, a_idle_sit),
    "idle_look_around": (192, a_idle_look_around),
    "sit_transition": (N_SIT_TR, a_sit_transition),
    "walk": (128, a_walk),
    "trot_run": (111, a_trot_run),
    "climb_edge": (115, a_climb_edge),
    "jump": (144, a_jump),
    "sleep": (270, a_sleep),
    "groom": (144, a_groom),
    "dragged": (77, a_dragged),
    "taskbar_rest": (227, a_taskbar_rest),
    "edge_peek": (157, a_edge_peek),
    "corner_stretch": (202, a_corner_stretch),
    "edge_react": (144, a_edge_react),
    "scratch_edge": (121, a_scratch_edge),
    "play_yarn": (136, a_play_yarn),
    "chase_butterfly": (128, a_chase_butterfly),
    "loaf_knead": (144, a_loaf_knead),
    "hover_purr": (195, a_hover_purr),
    "hover_curious": (180, a_hover_curious),
    "hover_chase_paw": (83, a_hover_chase_paw),
    "hover_stretch": (202, a_hover_stretch),
    "click_meow": (209, a_click_meow),
    "click_happy_hop": (87, a_click_happy_hop),
    "click_belly_roll": (224, a_click_belly_roll),
    "click_holy_blessing": (267, a_click_holy_blessing),
}


# ---------------------------------------------------------------------------
# In-betweens: every animation is entered from, and left to, one of three rest poses (played by transitions.py)
# ---------------------------------------------------------------------------

# animation: (rest pose, frames, does its first frame already move?)
LEADS: dict[str, tuple[callable, int, bool]] = {
    "idle_look_around": (sit, 34, True),
    "groom": (sit, 44, True),
    "chase_butterfly": (sit, 40, True),
    "loaf_knead": (sit, 26, False),
    "hover_purr": (sit, 32, True),
    "hover_curious": (sit, 34, True),
    "hover_chase_paw": (sit, 18, True),
    "click_meow": (sit, 22, False),
    "click_holy_blessing": (sit, 32, False),
    "edge_peek": (stand, 40, True),
    "corner_stretch": (stand, 24, False),
    "hover_stretch": (stand, 24, False),
    "edge_react": (stand, 22, False),
    "scratch_edge": (stand, 64, True),
    "play_yarn": (stand, 44, True),
    "click_happy_hop": (stand, 22, True),
    "sleep": (loaf, 80, False),
    "click_belly_roll": (loaf, 22, False),
    "climb_edge": (stand, 56, True),
}
MOVING_LEADS = {"walk": 32, "trot_run": 28, "dragged": 26}  # blended in while already walking or dangling

# What the rest pose needs so props arrive instead of popping up.
_APPROACH = {
    "play_yarn": {"props": {"yarn": (0.52, -0.055, 0.032, (0.0, (0.52 - 0.235) / 0.032, 0.0))}},
    "chase_butterfly": {"props": {"butterfly": (0.60, -0.15, 0.78, (math.radians(55.0), 0.0, 0.0), (0.4, 0.4, 0.4))}},
    "click_holy_blessing": {"halo": 0.0},
}


def _lead(name: str, s: float, way: int) -> dict:
    """Rest pose (s=0) to the animation's first frame (s=1), matching its speed there (cubic Hermite)."""
    rest, m, moving = LEADS[name]
    n, fn = ANIMS[name]
    h = s * s * (3.0 - 2.0 * s)
    first = blend(fn(0.0), fn(1.0 / n), way * m * s * s * (s - 1.0) / h) if moving else fn(0.0)
    p = blend({**rest(), **_APPROACH.get(name, {})}, first, h)
    p["eyes"] = max(0.0, min(1.0, p["eyes"]))
    if name == "chase_butterfly":  # wings keep beating in step with the loop
        x, y, z, r, (k, _, _) = p["props"]["butterfly"]
        p["props"]["butterfly"] = (x, y, z, r, (k, k * (0.4 + 0.6 * math.cos(8 * math.pi * (1.0 - s) * m / n) ** 2), k))
    return p


def a_lie_down(t):
    """Sit to loaf: the chest goes down while the forepaws step forward one at a time."""
    t *= N_LIE / (N_LIE - 1)
    a, b = sit(), loaf()
    p = blend(a, b, ease(t))
    for leg, start in (("fR", 0.05), ("fL", 0.35)):
        u = max(0.0, min(1.0, (t - start) / 0.55))
        x = a["paws"][leg][0] + (b["paws"][leg][0] - a["paws"][leg][0]) * ease(u)
        _, y, z, _ = p["paws"][leg]
        p["paws"][leg] = (x, y, z + 0.028 * math.sin(math.pi * u), 22.0 * math.sin(math.pi * u))
    return p


NOSE_ON = -52.0  # yaw that faces the camera (it sits at azimuth 38)


def _turn(rest: dict, t: float, steps: tuple) -> dict:
    """First half of an about-face, side view to nose-on; the app plays it backwards and mirrored for the second half."""
    k = 1.0 - math.cos(0.5 * math.pi * t)  # still accelerating at the end, where the mirrored half takes over
    b = math.sin(math.pi * t)
    p = rest
    _, rz, roll, yaw = p["root"]
    p["root"] = (-0.07 * k, rz, roll, yaw + (NOSE_ON - yaw) * k)  # -0.07: the camera's aim, so both halves meet
    p["spine"] = [(pt, yw * (1.0 - k) - 5.0 * b) for pt, yw in p["spine"]]
    hp, hy, hr = p["head"]
    p["head"] = (hp, hy * (1.0 - k) - 16.0 * b, hr)
    p["tail"] = [(pt, yw * (1.0 - k)) for pt, yw in p["tail"]]
    for leg, start, length in steps:
        up = math.sin(math.pi * max(0.0, min(1.0, (t - start) / length)))
        x, y, z, pitch = p["paws"][leg]
        p["paws"][leg] = (x, y, z + 0.032 * up, pitch + 25.0 * up)
    return p


N_LIE, N_TURN_STAND, N_TURN_SIT, N_DROP = 80, 44, 34, 18


def a_dragged_out(t):
    """Let go: from dangling to the nose-down fall, which brain.py starts at frame 84 of the jump and speeds up."""
    s = t * N_DROP / (N_DROP - 1)
    return blend(a_dragged(0.0), a_jump((84 + 4 * s) / 144), ease(s))


TRANSITIONS: dict[str, tuple[int, callable]] = {
    "lie_down": (N_LIE, a_lie_down),
    "dragged_out": (N_DROP, a_dragged_out),
    "turn_stand": (N_TURN_STAND, lambda t: _turn(stand(), t * N_TURN_STAND / (N_TURN_STAND - 1), (("fR", 0.0, 0.4), ("hL", 0.2, 0.4), ("fL", 0.4, 0.4), ("hR", 0.6, 0.4)))),
    "turn_sit": (N_TURN_SIT, lambda t: _turn(sit(), t * N_TURN_SIT / (N_TURN_SIT - 1), (("fR", 0.05, 0.45), ("fL", 0.5, 0.45)))),
}
for _name, _m in MOVING_LEADS.items():
    _n, _fn = ANIMS[_name]
    TRANSITIONS[f"{_name}_in"] = (_m, lambda t, m=_m, n=_n, fn=_fn: blend(stand(), fn(t * m / n), ease(t)))
    if _name != "dragged":
        TRANSITIONS[f"{_name}_out"] = (_m, lambda t, m=_m, n=_n, fn=_fn: blend(fn(t * m / n), stand(), ease(t + 1.0 / m)))
for _name, (_, _m, _moving) in LEADS.items():
    TRANSITIONS[f"{_name}_in"] = (_m, lambda t, name=_name, m=_m: _lead(name, (t * m + 1.0) / (m + 1.0), 1))
    if _moving:  # the others leave by playing the entrance backwards
        TRANSITIONS[f"{_name}_out"] = (_m, lambda t, name=_name, m=_m: _lead(name, 1.0 - (t * m + 1.0) / (m + 1.0), -1))


RIG_REV = 2  # bump when rig, shape, fur, props or light change: renders are cached by pose


def _rounded(v):
    if isinstance(v, dict):
        return {k: _rounded(v[k]) for k in sorted(v)}
    if isinstance(v, (list, tuple)):
        return [_rounded(x) for x in v]
    return round(float(v), 4) + 0.0


def jobs(outdir: str, names: list[str] | None, test: bool) -> list[tuple[str, dict]]:
    outdir = os.path.abspath(outdir)  # Blender resolves relative paths against the drive root
    os.makedirs(outdir, exist_ok=True)
    if test:
        return [(os.path.join(outdir, f"{name}.png"), TEST_POSES[name](0.0)) for name in names or list(TEST_POSES)]

    # Renders are named by a hash of their pose: equal poses render once, and a rerun only renders what changed.
    # frames.json maps each frame to [open, closed, openness]; half-shut eyes are a mix of both renders.
    clips = {**ANIMS, **TRANSITIONS}
    renders: dict[str, dict] = {}
    for step in (6, 1):  # every 6th frame first: a complete 24 fps set exists early
        for name in names or list(clips):
            n, fn = clips[name]
            recipe = []
            for i in range(0, n, step):
                pose = fn(i / n)
                e = float(pose["eyes"])
                ids = []
                for eyes in (1.0, 0.0) if 0.0 < e < 1.0 else (e, e):
                    q = {**pose, "eyes": eyes}
                    ids.append(hashlib.md5(repr((RIG_REV, _rounded(q))).encode()).hexdigest()[:12])
                    renders.setdefault(ids[-1], q)
                recipe.append([*ids, round(e, 3)])
            if step == 1:
                with open(os.path.join(outdir, f"{name}.frames.json"), "w") as fh:
                    json.dump(recipe, fh)
    todo = [(os.path.join(outdir, f"{k}.png"), q) for k, q in renders.items()]
    k, n = map(int, os.environ.get("CAT_PART", "0/1").split("/"))  # split the work between processes
    part = [job for job in todo[k::n] if not os.path.exists(job[0])]
    print(f"[anims] {len(todo)} unique renders, {len(part)} to do in part {k}/{n}", flush=True)
    return part
