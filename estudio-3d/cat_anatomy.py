"""Master reconciled anatomical blueprint for the 3D Maine Coon cat (Common Frame).

Reconciled from 5 morphometric specs in scratch/v2/spec/:
- proportions.json, head.json, torso.json, front_leg.json, hind_leg.json
Cross-checked against Poradowski et al. (2024) Vet. Sci. 11:522 (37 adult cats)
and measured hairless (Sphynx/Donskoy), shaved, skeletal, and radiographic references.

Common Frame:
- Units: metres
- Cat standing square on z = 0, facing +X, +Z up, +Y cat's left, midline y = 0
- Scale anchor: withers skin height = 0.310 m
- X anchor: hip joint (acetabulum) x = -0.185 m
- All surfaces in this module describe BARE SKIN (no fur).
"""

from __future__ import annotations

from mathutils import Vector

# ---------------------------------------------------------------------------
# Global Anchors & Scales
# ---------------------------------------------------------------------------
ORTHO_SCALE = 0.92  # camera frame width/height in metres (matches app framing)

# ---------------------------------------------------------------------------
# Reconciled Standing Torso Cross-Sections
# Format: (x, z_top, z_bot, half_width, z_widest, power_n)
# Interpolates torso.json & proportions.json: torso span -0.240 .. +0.208 m (0.448 m = 1.445 W)
# Laterally compressed deep ribcage (D/W ~ 1.41x) with ventral sternal keel (z_widest above mid)
# ---------------------------------------------------------------------------
TORSO_STATIONS: tuple[tuple[float, float, float, float, float, float], ...] = (
    # x       z_top   z_bot   half_w  z_wide  power_n
    (-0.240, 0.268, 0.240, 0.018, 0.255, 2.00),  # rump tip below tail root
    (-0.218, 0.285, 0.202, 0.039, 0.248, 2.00),  # ischial tuberosity / caudal rump
    (-0.185, 0.298, 0.178, 0.050, 0.244, 2.00),  # hip joint anchor
    (-0.145, 0.305, 0.175, 0.051, 0.245, 2.05),  # iliac wing / croup crest
    (-0.105, 0.308, 0.178, 0.047, 0.248, 2.00),  # caudal waist (L6-L7)
    (-0.065, 0.309, 0.176, 0.043, 0.250, 2.00),  # narrowest waist (L3-L5, athletic tuck-up)
    (-0.020, 0.307, 0.168, 0.047, 0.246, 2.05),  # cranial waist behind 13th rib
    ( 0.020, 0.306, 0.159, 0.051, 0.244, 2.15),  # caudal ribcage (12th-13th rib spring)
    ( 0.060, 0.306, 0.154, 0.050, 0.242, 2.25),  # deepest brisket / xiphoid sternal keel (D/W=1.52)
    ( 0.095, 0.309, 0.156, 0.049, 0.244, 2.25),  # post-scapula / T4-T6
    ( 0.118, 0.310, 0.162, 0.048, 0.248, 2.20),  # withers skin peak (z_top = 0.310)
    ( 0.145, 0.306, 0.173, 0.045, 0.250, 2.15),  # thoracic inlet / scapula plane
    ( 0.172, 0.290, 0.188, 0.040, 0.246, 2.10),  # pectoral breast front; neck emerges dorsally
    ( 0.194, 0.262, 0.205, 0.029, 0.238, 2.00),  # manubrium taper
    ( 0.208, 0.238, 0.216, 0.015, 0.228, 2.00),  # prosternum anterior tip
)

# Neck stations: (x, z, rx_sagittal, ry_lateral) rising from chest/withers into skull base C1
NECK_STATIONS: tuple[tuple[float, float, float, float], ...] = (
    (0.150, 0.254, 0.056, 0.046),
    (0.163, 0.269, 0.050, 0.042),
    (0.176, 0.284, 0.045, 0.039),
    (0.188, 0.298, 0.042, 0.037),
    (0.200, 0.312, 0.039, 0.036),  # C1 / occiput-atlas entry inside skull base
)

# Paired dorsal scapular blade ridge: (shoulder_xz, dorsal_rim_xz, dorsal_y, shoulder_y)
SCAPULA_SHOULDER_XZ = (0.160, 0.238)
SCAPULA_TOP_XZ = (0.112, 0.296)
SCAPULA_Y_DORSAL = 0.030
SCAPULA_Y_SHOULDER = 0.044

# ---------------------------------------------------------------------------
# Skeleton Joints & Limbs (Standing Square, Left Side = +Y)
# Verified against Poradowski et al. 2024 scaled to 0.310 m withers
# ---------------------------------------------------------------------------
HIPS_CENTER = Vector((-0.115, 0.0, 0.258))
PELVIS_TAIL = Vector((-0.230, 0.0, 0.252))
SPINE_PTS = (
    HIPS_CENTER,                  # hips / lumbar root
    Vector((-0.015, 0.0, 0.264)), # mid-lumbar (spine1 -> spine2)
    Vector((0.075, 0.0, 0.264)),  # mid-thorax (spine2 -> chest)
    Vector((0.148, 0.0, 0.268)),  # thoracic inlet / C7 (chest -> neck)
    Vector((0.200, 0.0, 0.312)),  # occiput-atlas C1 (neck -> head)
    Vector((0.289, 0.0, 0.305)),  # nose tip (head tip)
)

# Tail spline: relaxed gentle sweep (easy to droop down OR curl upward cleanly in anims.py)
TAIL_PTS: tuple[tuple[float, float, float, float], ...] = (
    # x       y    z      skin_radius
    (-0.236, 0.0, 0.266, 0.0168),  # sacral tail root
    (-0.282, 0.0, 0.254, 0.0138),
    (-0.332, 0.0, 0.234, 0.0115),
    (-0.382, 0.0, 0.218, 0.0096),
    (-0.432, 0.0, 0.214, 0.0080),
    (-0.480, 0.0, 0.224, 0.0066),
    (-0.522, 0.0, 0.244, 0.0054),  # total arc ~0.295 m (bare skin core)
)
TAIL = [Vector(p[:3]) for p in TAIL_PTS]


def front_leg(s: int) -> list[Vector]:
    """[shoulder, elbow, wrist, paw_ground_ref] for side s in (-1 right, +1 left)."""
    return [
        Vector((0.160, 0.046 * s, 0.240)),  # glenohumeral shoulder joint
        Vector((0.102, 0.041 * s, 0.148)),  # elbow (olecranon tip sits at x=0.086, z=0.163)
        Vector((0.118, 0.033 * s, 0.041)),  # wrist / carpus (pisiform bump at x=0.106, z=0.040)
        Vector((0.131, 0.032 * s, 0.012)),  # MCP knuckle / paw control target (sole at z=0)
    ]


def hind_leg(s: int) -> list[Vector]:
    """[hip, knee, hock, paw_ground_ref] for side s in (-1 right, +1 left)."""
    return [
        Vector((-0.185, 0.030 * s, 0.250)),  # acetabulum / hip pivot
        Vector((-0.122, 0.044 * s, 0.156)),  # stifle / knee: 104 deg, measured on square-standing cats
        Vector((-0.194, 0.038 * s, 0.076)),  # talocrural hock: 109 deg
        Vector((-0.160, 0.038 * s, 0.014)),  # MTP knuckle / paw control target (sole at z=0)
    ]


# Extra anatomical landmarks for SDF limb sculpting
FRONT_OLECRANON_REL_ELBOW = Vector((-0.016, 0.0, 0.015))
FRONT_PISIFORM_REL_WRIST = Vector((-0.012, 0.0, -0.001))
FRONT_PAW_CENTER_OFFSET = Vector((0.004, 0.0, -0.012))  # relative to MCP -> z=0 ground
FRONT_TOES_REL_PAW = (
    (0.008, -0.0135, 0.0058, 0.0060),  # Digit II (medial)
    (0.015, -0.0048, 0.0066, 0.0067),  # Digit III
    (0.015,  0.0048, 0.0066, 0.0067),  # Digit IV
    (0.008,  0.0135, 0.0058, 0.0060),  # Digit V (lateral)
)

HIND_PATELLA_REL_KNEE = Vector((0.012, 0.0, 0.0))
HIND_CALCANEUS_REL_HOCK = Vector((-0.012, 0.0, 0.011))
HIND_PAW_CENTER_OFFSET = Vector((0.009, 0.0, -0.014))  # relative to MTP -> z=0 ground
HIND_TOES_REL_PAW = (
    (0.008, -0.0105, 0.0064, 0.0052),
    (0.014, -0.0038, 0.0070, 0.0058),
    (0.014,  0.0038, 0.0070, 0.0058),
    (0.007,  0.0105, 0.0064, 0.0052),
)

# ---------------------------------------------------------------------------
# Reconciled Broad Feline / Maine Coon Head, Eyes, Muzzle & Ears
# Anchor: C1 = (0.200, 0, 0.312) -> E0 = (0.248, 0.0, 0.330)
# Adult Maine Coon: skull slightly taller than wide, concave stop, long straight bridge,
# square muzzle box (~70% of cheek width), plumb nose/lip/chin, tall high-set ears
# ---------------------------------------------------------------------------
HEAD_UNIT_SCALE = 1.15
E0 = Vector((0.248, 0.0, 0.330))        # midpoint between eye planes
HEAD = E0 + Vector((-0.022 * HEAD_UNIT_SCALE, 0.0, 0.0))  # skull centre for framing / halo
HEAD_PIVOT = SPINE_PTS[4]               # C1 neck-head pivot (0.200, 0, 0.312)

EYE_R = 0.0110 * HEAD_UNIT_SCALE
EYE_L = E0 + Vector((0.0080, 0.0188, -0.0004)) * HEAD_UNIT_SCALE
EYE_OPEN = (0.85, 0.62)                 # oval-roundish almond aperture (~19.5 x 14.0 mm)
EYE_SLANT_DEG = 11.0                    # outer canthus points at the outer ear base

# Face landmarks measured on adult Maine Coon photos (front + profile), eye spacing as the ruler
NOSE = E0 + Vector((0.0385, 0.0, -0.0250)) * HEAD_UNIT_SCALE
CHIN_POS = E0 + Vector((0.0240, 0.0, -0.0425)) * HEAD_UNIT_SCALE
WHISKER_PAD_CENTER_L = Vector((0.0250, 0.0128, -0.0318)) * HEAD_UNIT_SCALE
WHISKER_PAD_RADII = Vector((0.0118, 0.0134, 0.0086)) * HEAD_UNIT_SCALE

# Whisker follicles, left pad, unit (y, z): shared by the painted spots and the whisker roots
WHISKER_ROOTS = tuple(
    (row, col, 0.0118 + 0.0034 * col + 0.0006 * row, (-0.0258, -0.0288, -0.0318, -0.0347)[row])
    for row in range(4) for col in range(4 if row < 3 else 3)
)

# Head sagittal cross-sections rel E0 (unit scale, scaled by HEAD_UNIT_SCALE below)
_HEAD_STATIONS_UNIT: tuple[tuple[float, float, float, float, float, float], ...] = (
    # x        zt       zb       hw       zw       pn
    (-0.0620,  0.0085, -0.0145, 0.0185, -0.0020, 2.00),  # occiput
    (-0.0520,  0.0205, -0.0220, 0.0270,  0.0000, 2.05),
    (-0.0400,  0.0290, -0.0300, 0.0350, -0.0010, 2.10),  # rear ear base
    (-0.0260,  0.0345, -0.0372, 0.0400, -0.0030, 2.15),
    (-0.0140,  0.0348, -0.0415, 0.0418, -0.0050, 2.25),  # crown apex
    (-0.0040,  0.0298, -0.0440, 0.0418, -0.0070, 2.30),  # cheekbones
    ( 0.0055,  0.0236, -0.0455, 0.0395, -0.0095, 2.30),
    ( 0.0125,  0.0178, -0.0460, 0.0350, -0.0130, 2.25),  # forehead slope over the orbit
    ( 0.0178,  0.0122, -0.0462, 0.0288, -0.0170, 2.20),
    ( 0.0215,  0.0060, -0.0462, 0.0228, -0.0215, 2.05),  # stop, right at eye level
    ( 0.0240, -0.0040, -0.0462, 0.0195, -0.0260, 2.10),
    ( 0.0275, -0.0125, -0.0455, 0.0165, -0.0290, 2.20),  # straight bridge
    ( 0.0315, -0.0190, -0.0430, 0.0120, -0.0300, 2.20),  # core under nose and lip
)
HEAD_STATIONS: tuple[tuple[float, float, float, float, float, float], ...] = tuple(
    (x * HEAD_UNIT_SCALE, zt * HEAD_UNIT_SCALE, zb * HEAD_UNIT_SCALE,
     hw * HEAD_UNIT_SCALE, zw * HEAD_UNIT_SCALE, pn)
    for (x, zt, zb, hw, zw, pn) in _HEAD_STATIONS_UNIT
)

# Maine Coon ears: wide base, rounded top, backs sloping into the nape, ~1 ear-width apart
EAR_BASE_INNER_L = E0 + Vector((-0.0125, 0.0150, 0.0290)) * HEAD_UNIT_SCALE
EAR_BASE_OUTER_L = E0 + Vector((-0.0435, 0.0395, 0.0070)) * HEAD_UNIT_SCALE
EAR_TIP_L = E0 + Vector((-0.0345, 0.0470, 0.0520)) * HEAD_UNIT_SCALE
EAR_PIVOT_L = (EAR_BASE_INNER_L + EAR_BASE_OUTER_L) * 0.5


def eye_gaze(s: int) -> Vector:
    """Forward, almost parallel binocular gaze (~3 deg outward)."""
    return Vector((0.9985, 0.055 * s, 0.0)).normalized()
