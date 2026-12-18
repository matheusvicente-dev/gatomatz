"""Pose library + the 27 desktop-pet animations as pose(t) functions (t in [0, 1), looping)."""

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


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1])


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
    p["fur_lag"] = (0.0, 0.0, 0.0)  # so walk_out / trot_run_out blend the fur back to rest and end exactly on stand()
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
# The 27 animations at 144 fps (frame counts must match sprites.ANIM_FRAME_COUNTS)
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


# ---------------------------------------------------------------------------
# Picked up with the mouse: a hand holds the scruff and the app swings the sprite about it
# ---------------------------------------------------------------------------

CAM_AZ, CAM_EL = 38.0, 0.0  # cat3d.setup_render / place_camera
SCRUFF = (0.170, 0.334)  # rest XZ of the nape a hand grabs, carried by the neck bone (the app's pivot)


def scruff(p: dict) -> tuple[float, float]:
    """Forward kinematics XZ of the scruff, like shoulder()."""
    hx, hz, a = p["hips"]
    s = [pt for pt, _ in p["spine"]]
    pos = _add((hx, hz), rot((0.100, 0.006), a + s[0]))
    pos = _add(pos, rot((0.090, 0.000), a + s[0] + s[1]))
    pos = _add(pos, rot((0.073, 0.004), a + s[0] + s[1] + s[2]))
    return _add(pos, rot((SCRUFF[0] - 0.148, SCRUFF[1] - 0.268), a + sum(s) + p["neck"][0]))


def _unscreen(right: float, up: float, yaw: float) -> tuple[float, float]:
    """Rig XZ of the midline point that the camera shows at (right, up), the root at the origin."""
    b, el = math.radians(CAM_AZ - yaw), math.radians(CAM_EL)
    x = right / math.cos(b)
    return x, (up + x * math.sin(el) * math.sin(b)) / math.cos(el)


def screen(x: float, z: float, yaw: float) -> tuple[float, float]:
    """Camera right / up of the midline point (x, 0, z), the root at the origin."""
    b, el = math.radians(CAM_AZ - yaw), math.radians(CAM_EL)
    return x * math.cos(b), z * math.cos(el) - x * math.sin(el) * math.sin(b)


def hold(p: dict, right: float, up: float) -> None:
    """Slide the body so the scruff lands on that screen point."""
    x, z = _unscreen(right, up, p["root"][3])
    sx, sz = scruff(p)
    hx, hz, a = p["hips"]
    p["hips"] = (hx + x - sx, hz + z - sz, a)


def _view(yaw: float) -> tuple[float, float, float, float, float]:
    """Screen right (x, y) and the line of sight (x, y, z) in rig axes for a cat turned by root yaw."""
    b, y, el = math.radians(CAM_AZ - yaw), math.radians(yaw), math.radians(CAM_EL)
    tx, ty = math.sin(math.radians(CAM_AZ)) * math.cos(el), -math.cos(math.radians(CAM_AZ)) * math.cos(el)
    return math.cos(b), math.sin(b), tx * math.cos(y) + ty * math.sin(y), -tx * math.sin(y) + ty * math.cos(y), math.sin(el)


def spin(v, deg: float, yaw: float) -> tuple[float, float, float]:
    """Rotate a rig-axes vector about the line of sight: + swings a hanging limb toward screen +x."""
    k = _view(yaw)[2:]
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    d = sum(a * b for a, b in zip(k, v))
    kv = (k[1] * v[2] - k[2] * v[1], k[2] * v[0] - k[0] * v[2], k[0] * v[1] - k[1] * v[0])
    return tuple(v[i] * c + kv[i] * s + k[i] * d * (1.0 - c) for i in range(3))


def dangle(p: dict, leg: str, angle: float, length: float, joint, pitch: float, swing: float = 0.0) -> None:
    """Hang a paw from its shoulder / hip (angle in the cat's side plane, -90 = straight down), then swing it."""
    rx, rz = shoulder(p) if leg[0] == "f" else hip_joint(p)
    ry = (0.046 if leg[0] == "f" else 0.030) * (1 if leg.endswith("L") else -1)  # cat_anatomy shoulder / hip y
    a, yaw = math.radians(angle), p["root"][3]
    v = spin((length * math.cos(a), STAND_PAW_Y[leg] - ry, length * math.sin(a)), swing, yaw)
    # the toe only pitches, so it follows the swing's share about the rig's side axis
    set_paw(p, leg, rx + v[0], rz + v[2], pitch + _view(yaw)[3] * swing, y=ry + v[1], joint=spin(joint, swing, yaw))


def _two_bone(a, ra: float, b, rb: float) -> tuple[float, float]:
    """The point ra from a and rb from b, left of a -> b (straight line when out of reach)."""
    dx, dz = b[0] - a[0], b[1] - a[1]
    d = math.hypot(dx, dz)
    x = (ra * ra - rb * rb + d * d) / (2.0 * d)
    h = math.sqrt(max(0.0, ra * ra - x * x))
    return a[0] + (dx * x - dz * h) / d, a[1] + (dz * x + dx * h) / d


_ST = stand()
STAND_PAW_Y = {leg: v[1] for leg, v in _ST["paws"].items()}
VIEW0 = screen(*scruff(_ST), 0.0)  # the scruff on screen while standing: drag_lift raises it straight up from here
HIND_PAW = (_ST["paws"]["hR"][0], _ST["paws"]["hR"][2])  # planted hind paws, XZ
HIND_D0 = math.dist(hip_joint(_ST), HIND_PAW)
FRONT0 = (math.degrees(math.atan2(_ST["paws"]["fR"][2] - shoulder(_ST)[1], _ST["paws"]["fR"][0] - shoulder(_ST)[0])),
          math.dist((_ST["paws"]["fR"][0], _ST["paws"]["fR"][2]), shoulder(_ST)), _ST["joints"]["fR"], 0.0)

HANG_YAW = -28.0  # the held cat turns toward the viewer: a screen swing then moves the forelegs sideways, not into the chest
HANG_UP = 0.41  # scruff rise on screen, standing to hanging
# limb hangs: angle, length, wrist / hock relative to the paw, toe pitch
FRONT_HANG = (-55.0, 0.215, (-0.004, 0.0, 0.031), 72.0)  # ahead of the hip-parented elbow pole, or the elbow flips
HIND_HANG = (-78.0, 0.255, (-0.030, 0.0, 0.065), 62.0)
HANG_TAIL = [(10.0, 0.0), (6.0, 0.0), (-6.0, 0.0), (-26.0, 0.0), (-18.0, 0.0), (-22.0, 0.0)]
TAIL_SHARE = (0.55, 0.12, 0.12, 0.12, 0.12, 0.12)  # how the tail's swing spreads down its bones
LEG_SWING, TAIL_SWING = 27.0, 44.0


def _hang_body() -> dict:
    p = stand()
    p["root"] = (0.0, 0.0, 0.0, HANG_YAW)
    p["hips"] = (0.0, 0.0, -78.0)
    p["pelvis"] = -8.0
    p["spine"] = [(-3.0, 0.0), (-3.0, 0.0), (-2.0, 0.0)]
    p["neck"] = (52.0, 0.0, 0.0)
    p["head"] = (36.0, 0.0, 0.0)
    p["ears"] = 0.35
    p["tail"] = list(HANG_TAIL)
    p["ground"] = False
    return p


def _hang_forelegs(p: dict, w: float = 1.0, swing: float = 0.0) -> None:
    """Forelegs dangle from the shoulders, reaching forward as the chest turns vertical; w blends from the planted paws."""
    c = max(0.0, min(1.0, -(p["hips"][2] + sum(pt for pt, _ in p["spine"])) / 86.0))
    q = {**p, "paws": dict(p["paws"]), "joints": dict(p["joints"])}
    for leg in ("fL", "fR"):
        dangle(q, leg, *blend(FRONT0, FRONT_HANG, c)[:2], blend(FRONT0[2], FRONT_HANG[2], w),
               FRONT_HANG[3] * w, swing)
        p["paws"][leg] = blend(_ST["paws"][leg], q["paws"][leg], w)
        p["joints"][leg] = q["joints"][leg]


def hang(s: float = 0.0) -> dict:
    """Held up by the scruff; s in [-1, 1] trails the legs and tail toward screen +-x (the app swings the body)."""
    p = _hang_body()
    hold(p, VIEW0[0], VIEW0[1] + HANG_UP)
    _hang_forelegs(p, swing=LEG_SWING * s)
    for leg in ("hL", "hR"):
        dangle(p, leg, *HIND_HANG, swing=LEG_SWING * s)
    rx, ry, kx, ky, _ = _view(HANG_YAW)
    p["tail"] = [(pt + ky * w * TAIL_SWING * s, yw - kx * w * TAIL_SWING * s) for (pt, yw), w in zip(HANG_TAIL, TAIL_SHARE)]
    p["fur_lag"] = (0.10 * s * rx, 0.10 * s * ry, 0.0)
    return p


P_OFF = 0.62  # lift progress where the hind paws leave the floor
LIFT_BEND = 0.34  # the scruff rises slower at first, so the hind paws can stay down until P_OFF
HIND_D_OFF = 0.272  # hip joint to planted hind paw as they let go: nearly straight legs


def _rise(p: float) -> float:
    return HANG_UP * (p + LIFT_BEND * p * (p - 1.0))


def _planted(p: float) -> dict:
    """Lift with the hind paws still down: the body pivots up about them, the forepaws come off and dangle."""
    u = p / P_OFF
    q = stand()
    q["spine"] = [(-2.0 * u, 0.0), (-2.0 * u, 0.0), (-1.0 * u, 0.0)]
    q["neck"] = (-2.0 + 32.0 * u, 0.0, 0.0)
    q["head"] = (3.0 + 17.0 * u, 0.0, 0.0)
    q["ears"] = 0.2 * u
    q["hips"] = (0.0, 0.0, 0.0)
    v = _sub(scruff(q), hip_joint(q))  # hip joint to scruff, body unpitched
    s = _unscreen(VIEW0[0], VIEW0[1] + _rise(p), 0.0)
    d = HIND_D0 + (HIND_D_OFF - HIND_D0) * u
    hj = _two_bone(HIND_PAW, d, s, math.hypot(*v))  # hip joint: on its leg's reach around the paw, its body's around the scruff
    a = math.degrees(math.atan2(v[1], v[0]) - math.atan2(s[1] - hj[1], s[0] - hj[0]))
    q["hips"] = (0.0, 0.0, a)
    hold(q, VIEW0[0], VIEW0[1] + _rise(p))
    st = q["tail"][0][0]
    q["tail"][0] = (st - a, 0.0)  # the tail keeps its standing sweep instead of dropping onto the floor
    leg_dir = _sub(hip_joint(q), HIND_PAW)
    n = math.hypot(*leg_dir)
    for leg in ("hL", "hR"):  # straightening legs: the hock comes onto the paw-to-hip line
        hock = (0.066 * leg_dir[0] / n - 0.012 * leg_dir[1] / n, 0.0, 0.066 * leg_dir[1] / n + 0.012 * leg_dir[0] / n)
        q["joints"][leg] = blend(_ST["joints"][leg], hock, u)
    _hang_forelegs(q, ease(min(1.0, p / 0.16)))
    return q


def _lifted(p: float) -> dict:
    """Off the floor: the body swings in under the hand and turns to the viewer, the hind legs hang."""
    v = (p - P_OFF) / (1.0 - P_OFF)
    k = ease(v)
    off = _planted(P_OFF)
    q = blend(off, _hang_body(), k)
    hold(q, VIEW0[0], VIEW0[1] + _rise(p))
    hj = hip_joint(off)
    a0 = math.degrees(math.atan2(HIND_PAW[1] - hj[1], HIND_PAW[0] - hj[0]))
    d0 = math.dist(HIND_PAW, hj)
    for leg in ("hL", "hR"):
        dangle(q, leg, a0 + (HIND_HANG[0] - a0) * k, d0 + (HIND_HANG[1] - d0) * k,
               blend(off["joints"][leg], HIND_HANG[2], k), HIND_HANG[3] * k)
    _hang_forelegs(q)
    q["ground"] = False
    return q


N_LIFT, N_HANG = 49, 33


def a_drag_lift(t):
    """Not played in time: the app shows frame i for lift progress p = i / 48 (0 standing, 1 hanging = dragged frame 16)."""
    p = t * N_LIFT / (N_LIFT - 1)
    if p < 1e-9:
        return stand()
    if p > 1.0 - 1e-9:
        return hang()
    return _planted(p) if p <= P_OFF else _lifted(p)


def a_dragged(t):
    """Not played in time: frame j is the limbs' swing lag s = (j - 16) / 16 while the app swings the sprite."""
    s = (t * N_HANG - (N_HANG - 1) / 2) / ((N_HANG - 1) / 2)
    return hang(0.0 if abs(s) < 1e-9 else s)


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
# Cardboard box animations: enter from stand(), cozy idle loop, exit to stand()
# ---------------------------------------------------------------------------

N_BOX_SIT = 192
N_BOX_IN = 186
N_BOX_OUT = 168

BOX_YAW = -36.0
BOX_CAT_RX = 0.035
# Center box around the seated cat's body midpoint (~x_local = -0.044) rotated by BOX_YAW
_BOX_RAD = math.radians(BOX_YAW)
BOX_POS = (BOX_CAT_RX - 0.044 * math.cos(_BOX_RAD), -0.044 * math.sin(_BOX_RAD), 0.0)


def _box_prop(scale: float) -> tuple:
    return (BOX_POS[0], BOX_POS[1], 0.0, (0.0, 0.0, _BOX_RAD), (scale, scale, scale))


def _box_sit_base(breathe: float = 0.0) -> dict:
    """Compact upright sit tucked cleanly inside the cardboard box."""
    p = R.rest_pose()
    p["hips"] = (-0.095, 0.100 + 0.0025 * breathe, -49.0)
    p["pelvis"] = 21.0
    p["spine"] = [(-4.0 + 0.8 * breathe, 0.0), (10.0, 0.0), (14.0, 0.0)]
    p["neck"] = (10.0, 0.0, 0.0)
    p["head"] = (10.0, -14.0, 0.0)
    sx, _ = shoulder(p)
    for leg, sgn in (("fL", 1), ("fR", -1)):
        set_paw(p, leg, sx + 0.015, 0.015, pitch=0.0, y=0.028 * sgn, joint=(-0.018, 0.0, 0.030))
    hx, _ = hip_joint(p)
    for leg, sgn in (("hL", 1), ("hR", -1)):
        set_paw(p, leg, hx + 0.095, 0.016, y=0.042 * sgn, joint=(-0.062, 0.0, 0.008))
    # Immediately bend tail sharply sideways at root so entire tail stays coiled well inside cavity
    p["tail"] = [(26.0, 72.0), (2.0, 55.0), (2.0, 40.0), (2.0, 28.0), (0.0, 20.0), (0.0, 14.0)]
    p["root"] = (BOX_CAT_RX, 0.0, 0.0, BOX_YAW)
    p["fur_lag"] = (0.0, 0.0, 0.0)
    p["props"] = {"box": _box_prop(1.0)}
    return p


def _ear_flick(u: float, center: float, half_w: float) -> float:
    d = abs(u - center)
    return 0.36 * (0.5 + 0.5 * math.cos(math.pi * d / half_w)) if d < half_w else 0.0


def a_box_sit(t):
    u = t % 1.0
    br = osc(u)
    p = _box_sit_base(breathe=br)
    p["neck"] = (10.0 + 1.2 * math.sin(2.0 * math.pi * u), 5.0 * osc(u), 0.0)
    p["head"] = (10.0 + 2.5 * osc(u, 0.25), -14.0 + 22.0 * osc(u), 6.0 * osc(u, 0.15))
    p["ears"] = -0.18 + _ear_flick(u, 0.28, 0.06) + _ear_flick(u, 0.74, 0.05)
    p["eyes"] = blink(u, 0.48, 0.62, ramp=0.06)
    return p


def _box_crouch_outside(rx: float = -0.345, ryaw: float = -28.0, coil: float = 0.0, head_roll: float = 0.0) -> dict:
    """Compact upright sit-crouch outside the -X wall eyeing the box rim (tail curled safely up/+Y)."""
    p = stand()
    p["root"] = (rx, 0.0, 0.0, ryaw)
    p["hips"] = (-0.095, 0.138 - 0.008 * coil, -40.0 - 4.0 * coil)
    p["pelvis"] = 16.0
    p["spine"] = [(-2.0, 0.0), (10.0, 0.0), (14.0, 0.0)]
    p["neck"] = (8.0 + 4.0 * coil, 4.0, 0.0)
    p["head"] = (4.0 - 8.0 * coil, -6.0, head_roll)
    p["ears"] = -0.25 - 0.05 * coil
    for leg, sgn in (("fL", 1), ("fR", -1)):
        set_paw(p, leg, 0.048, 0.012, pitch=0.0, y=0.030 * sgn, joint=(-0.026, 0.0, 0.032))
    for leg, sgn in (("hL", 1), ("hR", -1)):
        set_paw(p, leg, -0.112, 0.014, pitch=0.0, y=0.038 * sgn, joint=(-0.056, 0.0, 0.028))
    # Tail curled UP (+pitch) and toward +Y (-yaw) behind haunch so fx stays cleanly inside >= 0.095
    p["tail"] = [(44.0, -30.0), (28.0, -32.0), (18.0, -24.0), (10.0, -16.0), (4.0, -10.0), (0.0, -6.0)]
    p["fur_lag"] = (0.0, 0.0, 0.0)
    return p


def _step_paws(p: dict, u_walk: float, pairs: tuple, lift: float = 0.032) -> None:
    """Apply two gentle stepping paw lifts over u_walk in [0, 1], keeping toes above z=0."""
    for legs, start, dur in pairs:
        s = max(0.0, min(1.0, (u_walk - start) / dur))
        if 0.0 < s < 1.0:
            arc = math.sin(math.pi * s)
            for leg in legs:
                x, y, z, pt = p["paws"][leg]
                p["paws"][leg] = (x, y, z + lift * arc, pt - 16.0 * arc)


def _box_hop_pose(
    rx: float, rz: float, ryaw: float, hip_pitch: float,
    f_local: tuple[float, float, float], h_local: tuple[float, float, float],
    neck_p: float, head_p: float, tail_p: tuple[float, ...],
    fur_lag: tuple[float, float, float], box_scale: float = 1.0,
) -> dict:
    p = _box_crouch_outside(rx=rx, ryaw=ryaw)
    p["root"] = (rx, rz, 0.0, ryaw)
    p["hips"] = (-0.095, 0.155, hip_pitch)
    p["pelvis"] = 12.0
    p["spine"] = [(-2.0, 0.0), (6.0, 0.0), (8.0, 0.0)]
    p["neck"] = (neck_p, 0.0, 0.0)
    p["head"] = (head_p, -6.0, 0.0)
    p["ears"] = 0.10
    for leg, sgn in (("fL", 1), ("fR", -1)):
        set_paw(p, leg, f_local[0] + (0.010 if sgn < 0 else 0.0), f_local[1], pitch=f_local[2],
                y=0.030 * sgn, joint=(-0.024, 0.0, 0.032))
    for leg, sgn in (("hL", 1), ("hR", -1)):
        set_paw(p, leg, h_local[0] + (-0.010 if sgn < 0 else 0.0), h_local[1], pitch=h_local[2],
                y=0.038 * sgn, joint=(-0.048, 0.0, 0.038))
    p["tail"] = [(a, -22.0 if i > 0 else -16.0) for i, a in enumerate(tail_p)]
    p["fur_lag"] = fur_lag
    p["props"] = {"box": _box_prop(box_scale)}
    return p


def _piecewise_catmull(poses: list[dict], ts: tuple[float, ...], x: float) -> dict:
    """Evaluate Catmull-Rom spline with phantom endpoint extensions over monotonic ts."""
    pts = [poses[0], *poses, poses[-1]]
    ext_ts = (2.0 * ts[0] - ts[1], *ts, 2.0 * ts[-1] - ts[-2])
    i = max(j for j in range(1, len(ext_ts) - 2) if ext_ts[j] <= x)
    return _catmull(pts[i - 1 : i + 3], ext_ts[i - 1 : i + 3], x)


def a_box_sit_in(t):
    """Stand -> step back as box grows -> curious crouch -> hop cleanly over rim -> cozy box_sit(0)."""
    u = t * N_BOX_IN / (N_BOX_IN - 1)
    if u <= 1e-9:
        return stand()
    if u >= 1.0 - 1e-9:
        return a_box_sit(0.0)

    box_spec = None
    if u >= 0.12:
        sc = 1.0 if u >= 0.28 else 0.02 + 0.98 * ease((u - 0.12) / 0.16)
        box_spec = _box_prop(sc)

    crouch0 = _box_crouch_outside(rx=-0.345, ryaw=-28.0, coil=0.0)
    land = blend(_box_sit_base(), _box_crouch_outside(rx=BOX_CAT_RX, ryaw=BOX_YAW, coil=0.7), 0.25)
    land["root"] = (BOX_CAT_RX, 0.0, 0.0, BOX_YAW)
    land["hips"] = (-0.095, 0.108, -46.0)
    land["tail"] = list(_box_sit_base()["tail"])
    land["props"] = {"box": _box_prop(1.0)}

    if u <= 0.26:
        s_in = u / 0.26
        st = stand()
        p = blend(st, crouch0, ease(s_in))
        k_rx = ease(max(0.0, (s_in - 0.12) / 0.88))
        k_yaw = ease(min(1.0, s_in * 1.4))
        k_tail = ease(min(1.0, s_in * 2.2))
        p["root"] = (-0.345 * k_rx, 0.0, 0.0, -28.0 * k_yaw)
        p["tail"] = blend(st["tail"], crouch0["tail"], k_tail)
        _step_paws(p, s_in, ((("fR", "hL"), 0.04, 0.44), (("fL", "hR"), 0.46, 0.46)))
    elif u <= 0.40:
        s = (u - 0.26) / 0.14
        if s < 0.5:
            tilt = 10.0 * math.sin(math.pi * (s / 0.5))
            p = _box_crouch_outside(rx=-0.345, ryaw=-28.0, coil=0.15 * ease(s / 0.5), head_roll=tilt)
        else:
            p = _box_crouch_outside(rx=-0.345, ryaw=-28.0, coil=0.15 + 0.85 * ease((s - 0.5) / 0.5))
    elif u <= 0.80:
        v = (u - 0.40) / 0.40
        coil = _box_crouch_outside(rx=-0.345, ryaw=-28.0, coil=1.0)
        coil["props"] = {"box": _box_prop(1.0)}
        launch = _box_hop_pose(-0.30, 0.19, -29.0, -34.0, (0.05, 0.14, -22.0), (-0.13, 0.03, 28.0),
                               18.0, 8.0, (38.0, 22.0, 12.0, 6.0, 0.0, -4.0), (-0.12, 0.0, -0.10))
        apex = _box_hop_pose(-0.16, 0.33, -32.0, -18.0, (0.05, 0.10, 14.0), (-0.11, 0.10, 22.0),
                             10.0, 6.0, (34.0, 18.0, 8.0, 2.0, -2.0, -4.0), (-0.18, 0.0, 0.02))
        drop_in = _box_hop_pose(0.020, 0.18, -35.0, -42.0, (0.04, 0.04, 6.0), (-0.10, 0.06, 14.0),
                                10.0, 10.0, (26.0, 2.0, 2.0, 2.0, 0.0, 0.0), (-0.08, 0.0, 0.08))
        drop_in["tail"] = [(26.0, 68.0), (2.0, 52.0), (2.0, 38.0), (2.0, 26.0), (0.0, 18.0), (0.0, 12.0)]
        p = _piecewise_catmull([coil, launch, apex, drop_in, land], (0.0, 0.20, 0.50, 0.78, 1.0), v)
    else:
        p = blend(land, a_box_sit(0.0), ease((u - 0.80) / 0.20))

    if box_spec is not None:
        p["props"] = {"box": box_spec}
    else:
        p.pop("props", None)
    return p


def a_box_sit_out(t):
    """box_sit(0) -> rise & spring cleanly over rim -> land outside -> box shrinks -> step back to stand()."""
    u = t * N_BOX_OUT / (N_BOX_OUT - 1)
    if u <= 1e-9:
        return a_box_sit(0.0)
    if u >= 1.0 - 1e-9:
        return stand()

    box_spec = None
    if u < 0.78:
        sc = 1.0 if u <= 0.62 else 1.0 - 0.98 * ease((u - 0.62) / 0.16)
        box_spec = _box_prop(sc)

    prep = _box_sit_base()
    prep["root"] = (BOX_CAT_RX, 0.0, 0.0, -42.0)
    prep["hips"] = (-0.095, 0.125, -42.0)
    prep["neck"] = (10.0, -6.0, 0.0)
    prep["head"] = (8.0, -10.0, 0.0)

    if u <= 0.16:
        p = blend(a_box_sit(0.0), prep, ease(u / 0.16))
    elif u <= 0.56:
        v = (u - 0.16) / 0.40
        rise = _box_hop_pose(0.018, 0.24, -48.0, -34.0, (0.05, 0.10, -10.0), (-0.11, 0.10, 22.0),
                             12.0, 8.0, (32.0, 18.0, 8.0, 2.0, -2.0, -4.0), (0.08, 0.0, -0.08))
        rise["tail"] = [(34.0, 6.0), (16.0, 4.0), (10.0, 0.0), (4.0, 0.0), (0.0, 0.0), (0.0, 0.0)]
        apex = _box_hop_pose(-0.16, 0.34, -42.0, -16.0, (0.05, 0.10, 14.0), (-0.11, 0.11, 22.0),
                             10.0, 6.0, (34.0, 18.0, 8.0, 2.0, -2.0, -4.0), (0.16, 0.0, 0.02))
        desc = _box_hop_pose(-0.32, 0.20, -30.0, -30.0, (0.05, 0.06, -8.0), (-0.11, 0.06, 10.0),
                             10.0, 4.0, (38.0, 22.0, 12.0, 6.0, 0.0, -4.0), (0.10, 0.0, 0.08))
        land = _box_crouch_outside(rx=-0.345, ryaw=-28.0, coil=0.75)
        land["props"] = {"box": _box_prop(1.0)}
        p = _piecewise_catmull([prep, rise, apex, desc, land], (0.0, 0.22, 0.52, 0.80, 1.0), v)
    elif u <= 0.72:
        land = _box_crouch_outside(rx=-0.345, ryaw=-28.0, coil=0.75)
        ready = _box_crouch_outside(rx=-0.345, ryaw=-28.0, coil=0.05)
        p = blend(land, ready, ease((u - 0.56) / 0.16))
    else:
        ready = _box_crouch_outside(rx=-0.345, ryaw=-28.0, coil=0.05)
        st = stand()
        w = (u - 0.72) / 0.28
        p = blend(ready, st, ease(w))
        k_tail = ease(max(0.0, (w - 0.45) / 0.55))
        p["tail"] = blend(ready["tail"], st["tail"], k_tail)
        _step_paws(p, w, ((("fR", "hL"), 0.06, 0.44), (("fL", "hR"), 0.48, 0.46)))

    if box_spec is not None:
        p["props"] = {"box": box_spec}
    else:
        p.pop("props", None)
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
    "dragged": (N_HANG, a_dragged),
    "drag_lift": (N_LIFT, a_drag_lift),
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
    "box_sit": (N_BOX_SIT, a_box_sit),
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
MOVING_LEADS = {"walk": 32, "trot_run": 28}  # blended in while already walking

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
    """Let go: from the still hang to the nose-down fall, which brain.py starts at frame 84 of the jump and speeds up."""
    s = t * N_DROP / (N_DROP - 1)
    return blend(hang(), a_jump((84 + 4 * s) / 144), ease(s))


TRANSITIONS: dict[str, tuple[int, callable]] = {
    "lie_down": (N_LIE, a_lie_down),
    "dragged_out": (N_DROP, a_dragged_out),
    "turn_stand": (N_TURN_STAND, lambda t: _turn(stand(), t * N_TURN_STAND / (N_TURN_STAND - 1), (("fR", 0.0, 0.4), ("hL", 0.2, 0.4), ("fL", 0.4, 0.4), ("hR", 0.6, 0.4)))),
    "turn_sit": (N_TURN_SIT, lambda t: _turn(sit(), t * N_TURN_SIT / (N_TURN_SIT - 1), (("fR", 0.05, 0.45), ("fL", 0.5, 0.45)))),
    "box_sit_in": (N_BOX_IN, a_box_sit_in),
    "box_sit_out": (N_BOX_OUT, a_box_sit_out),
}
for _name, _m in MOVING_LEADS.items():
    _n, _fn = ANIMS[_name]
    TRANSITIONS[f"{_name}_in"] = (_m, lambda t, m=_m, n=_n, fn=_fn: blend(stand(), fn(t * m / n), ease(t)))
    TRANSITIONS[f"{_name}_out"] = (_m, lambda t, m=_m, n=_n, fn=_fn: blend(fn(t * m / n), stand(), ease(t + 1.0 / m)))
for _name, (_, _m, _moving) in LEADS.items():
    TRANSITIONS[f"{_name}_in"] = (_m, lambda t, name=_name, m=_m: _lead(name, (t * m + 1.0) / (m + 1.0), 1))
    if _moving:  # the others leave by playing the entrance backwards
        TRANSITIONS[f"{_name}_out"] = (_m, lambda t, name=_name, m=_m: _lead(name, 1.0 - (t * m + 1.0) / (m + 1.0), -1))


RIG_REV = 3  # bump when rig, shape, fur, props, light or camera change: renders are cached by pose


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
