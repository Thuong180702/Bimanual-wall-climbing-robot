"""Cable harness of the real robot -- the left arm (the right is its mirror about y = 0).

Routing (user ruling 2026-11-29): inside where a drive is hollow and its ends are reachable, outside
otherwise. In the arm only the elbow qualifies (the X15's 21.5 mm bore, the forearm bored to match);
the shoulder is outside (the abduction drive's hollow opens onto the upper arm's back plate with 2 mm
to the bracket flange behind it, and the rotation cap's hole has 6 mm under the abduction barrel).

Bundles (diameters with sleeve): the arm trunk 12 mm (48 V pair 12 AWG + the L1 and L2 CAN pairs)
to the elbow, 10 mm after it (L1 ends at the X15); each drive's drop 8 mm (48 V + CAN to its
connector); the gauge cable 4 mm. Connector points are ESTIMATES on each drive's housing near where
the trunk passes (ponytail: move them onto the vendors' drawings -- ENCOS's are images only).

A cable is fixed to one link (`rigid`, clipped to it), or crosses joints (`loop`: between two links,
its slack drawn at the zero pose; posed, each point takes the joints between its two links at the
fraction of the way along it -- a loop round a joint's own axis winds and unwinds like a clock spring).

(2026-12-01) Redrawn on the 0.85 robot (arm layout C, legs with direct A10020 cartridges) to look at the routing;
no clearance or slack checks were run on it (the user's call). Frames: 0 chest, 1 shoulder bracket (flexion), 2 upper arm (abduction), 3 humerus (rotation), 4 forearm
(elbow), 5 wrist link (roll), 6 gimbal (wrist flexion), 7 hand (deviation), 8 hook (finger); chest
frame mm, the arm hanging (all joints 0).

    python cad/src/real/harness.py         # clearance of every cable at the zero pose, the hang and
                                           # each joint at its ends; writes STEP/real/harness_arm_L.step
"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cadgen import build123d as bd
from real import arm as A

TRUNK, TRUNK2, DROP, GAUGE_W = 12.0, 10.0, 8.0, 4.0
JOINTS = (A.about_flexion, A.about_abduction, A.about_rotation, A.about_elbow,
          A.about_roll, A.about_wrist_flexion, A.about_deviation, A.about_finger)

def uloop(A, B, n, L, k=7):
    """a slack loop from A to B, bulging toward n, exactly L long (mm): the shape a free cable takes"""
    A, B, n = bd.Vector(*A), bd.Vector(*B), bd.Vector(*n).normalized()

    def pts(h):
        out = []
        for i in range(k):
            t = i / (k - 1)
            out.append(tuple(A + (B - A) * t + n * (h * math.sin(math.pi * t))))
        return out
    lo, hi = 0.0, 400.0
    for _ in range(40):
        h = (lo + hi) / 2
        lo, hi = (h, hi) if _length(pts(h)) < L else (lo, h)
    return pts((lo + hi) / 2)


def _length(pts):
    return bd.Spline(*[bd.Vector(*p) for p in pts]).length


# name: (kind, frame(s), diameter, control points at the zero pose). (2026-12-01) redrawn on the 0.85 robot, arm layout C,
# for the look only (no clearance or slack checks run on it): the points follow the parts' constants
_E, _F, _R, _W = A.ELB_Z, A.FY, A.FR_Z, A.WZ
_XB = A.EY + A.X15_L + 34.0               # outboard of the humerus plate's lip (y 378) on the way to the elbow bore
ARM = {
    # chest: the power board's arm feed up to the side plate's rear window (x -78..-14, z 310..345)
    "trunk chest": ("rigid", 0, TRUNK, [(-60, 56, 292), (-60, 68, 312), (-55, 84, 324), (-50, 100, 328)]),
    "CAN MCU L": ("rigid", 0, 6.0, [(55, 15, 279), (20, 50, 298), (-30, 74, 318), (-48, 86, 325)]),
    "drop flexion": ("rigid", 0, DROP, [(-55, 80, 322), (-52, 55, 338), (-46, 30, 362)]),
    # over the shoulder: from the window to the upper arm's back plate on the abduction axis (flexion moves it 34 mm
    # off its axis, abduction not at all)
    "loop shoulder": ("loop", (0, 2), TRUNK, uloop((-50, 100, 328), (-34, A.ABD_Y, A.ZS), (-1, 0, -0.3), 280)),
    # upper arm: behind the back plate, out past the rotation cap (r 85) to the outboard side
    "trunk upper arm": ("rigid", 2, TRUNK, [(-34, A.ABD_Y, A.ZS), (-44, 262, 428), (-46, 305, 400), (-80, 280, 368),
                                            (-99, 240, 352), (-99, A.ABD_Y, 344)]),
    "drop rotation": ("rigid", 2, DROP, [(-80, 280, 368), (-86, 262, 345), (-83, 258, 330)]),
    # the abduction X15's housing is the bracket's: its drop crosses flexion only, to the hub cup's rear wall, then
    # over the cup to the X15's connector boss in front (x 69 .. 90)
    "drop abduction": ("loop", (0, 1), DROP, uloop((-50, 102, 339), (-65, 122, A.ZS + 10), (-1, 0, -0.3), 285)),
    "drop abduction bracket": ("rigid", 1, DROP, [(-65, 122, A.ZS + 10), (-40, 122, 480), (0, 124, 495), (40, 140, 515),
                                                   (60, 170, 525), (70, 190, 528)]),
}
# the shoulder rotation (z through (0, ABD_Y), -70..90): a free loop behind the drive, bulging outboard, from the upper
# arm beside its cap down to the humerus's top plate (z 239 .. 249), both ends ~100 mm off the axis
ARM["loop rotation"] = ("loop", (2, 3), TRUNK, uloop((-99, A.ABD_Y, 344), (-99.5, 242.5, A.TP0 + 17), (-1, 0.3, 0), 205))
ARM.update({
    # humerus: behind its top plate, out past the lip (y 378) and down outside the outboard plate into the elbow X15's
    # bore at its connector boss (y 354 .. 375)
    "trunk humerus": ("rigid", 3, TRUNK, [(-99.5, 242.5, A.TP0 + 17), (-101, 300, A.TP0 + 12), (-98, _XB, A.TP0 + 2),
                                          (-55, _XB + 2, _E + 52), (-15, _XB + 2, _E + 18), (0, _XB - 4, _E + 2),
                                          (0, _XB - 12, _E)]),
    "drop elbow": ("rigid", 3, DROP, [(-35, _XB + 2, _E + 42), (5, _XB + 1, _E + 52), (25, _XB - 4, _E + 54)]),
    # through the X15's bore: the elbow turns it about its own axis
    "loop elbow": ("loop", (3, 4), TRUNK2, [(0, _XB - 12, _E), (0, A.EY + 40, _E), (0, A.EY - 17, _E)]),
    # forearm: out of the hub's bore between the side arms, over the ring plate (z 142) to its inboard edge (y 146)
    # and down outside the roll bearing's cup (r 76)
    "trunk forearm": ("rigid", 4, TRUNK2, [(0, A.EY - 17, _E), (0, 235, _E - 4), (0, 170, _R + 72), (0, 128, _R + 58),
                                           (-8, 132, _R + 27)]),
    "drop roll": ("rigid", 4, DROP, [(0, 235, _E - 4), (0, 205, _R + 80)]),
    # the forearm roll (+-85): a loop down from the forearm to under the wrist link's disc, inboard
    "loop roll": ("loop", (4, 5), TRUNK2, uloop((-8, 132, _R + 27), (-14, 132, _R - 23), (-1, -0.3, 0), 180)),
    # the wrist link: across under its top plate toward the gimbal; the wrist (flexion y and deviation x through W)
    # crossed in one loop to the hand near W on the inboard side, down to the gauge node and the finger's drop
    "loop wrist": ("loop", (5, 7), TRUNK2, uloop((-14, 132, _R - 23), (-14, 169, _W - 12), (-1, -0.5, 0), 170)),
    "trunk hand": ("rigid", 7, TRUNK2, [(-14, 169, _W - 12), (-6, 182, _W - 16), (-5, 190, A.NODE_C[2] + 6)]),
    "drop finger": ("rigid", 7, DROP, [(-6, 180, _W - 15), (-22, 160, _W - 25), (-34, 140, _W - 42), (-38, 125, A.FZ + 20)]),
    # the wrist drives: flexion (its board behind y ~350, frame 5) behind the wrist, round the wrist link's down plate; deviation (board behind x ~104, frame 6) from the wrist link in a loop
    "drop wrist flexion": ("rigid", 5, DROP, [(-14, 132, _R - 23), (-30, 165, _R - 20), (-52, 240, _R - 26), (-54, 305, _R - 34),
                                               (-40, 345, 30)]),
    "drop deviation": ("loop", (5, 6), DROP, uloop((30, 160, _R - 20), (104, 170, 26), (0.3, -1, 0.3), 110)),
    # the gauge cable: the node across the finger joint to the hook web's top front edge
    "gauge node lead": ("rigid", 7, GAUGE_W, [(-16, 189, -46), (-23, 184, -49),
                                                (-43, 182, -54), (-55, 187, -67),
                                                (-55, 203, -85), (-49, 210, -99)]),
    "gauge cable": ("loop", (7, 8), GAUGE_W, uloop((-49, 210, -99), (12, A.FO_Y + 17, A.FZ - 24),
                                                   (0, 1, -0.4), 170)),
})


def _frames(q, chain=JOINTS):
    """T0..Tn for the joint angles q (deg)"""
    T = [bd.Location()]
    for f, a in zip(chain, q):
        T.append(T[-1] * f(a))
    return T


def _blend(q, a, b, t, chain=JOINTS):
    """the frame of a point t of the way along a loop from frame a to frame b"""
    if a > b:
        return _blend(q, b, a, 1.0 - t, chain)
    T = _frames(q, chain)[a]
    for f, x in zip(chain[a:b], q[a:b]):
        T = T * f(x * t)
    return T


FREE_LOOPS = {"drop abduction", "loop roll", "loop wrist", "drop deviation", "gauge cable"}


def free_curve(points, length):
    # A service loop lies on a circular arc through its two clamp points.
    # Solve the subtended angle using the free wire length and the chord.
    from scipy.optimize import brentq
    a, b = bd.Vector(*points[0]), bd.Vector(*points[-1])
    chord = b-a
    ratio = chord.length / length
    if ratio >= 1:
        raise ValueError("Cable endpoints exceed the free length")
    axis = chord.normalized()
    middle = (a+b)*0.5
    offset = bd.Vector(*points[len(points)//2])-middle
    normal = (offset-axis*axis.dot(offset)).normalized()
    half = brentq(lambda t: math.sin(t)/t-ratio, 1e-8, math.pi)
    radius = length/(2*half)
    return [tuple(middle + axis*(radius*math.sin(t)) + normal*(radius*(math.cos(t)-math.cos(half))))
            for t in (-half+2*half*i/16 for i in range(17))]


def posed(q=(0,) * 8, table=None, chain=JOINTS):
    """{name: (diameter, points)} at joint angles q"""
    out = {}
    for n, (kind, fr, d, pts) in (ARM if table is None else table).items():
        if kind == "rigid":
            T = _frames(q, chain)[fr]
            out[n] = (d, [tuple((T * bd.Pos(*p)).position) for p in pts])
        else:
            L = [0.0]
            for p, s in zip(pts, pts[1:]):
                L.append(L[-1] + math.dist(p, s))
            out[n] = (d, [tuple((_blend(q, fr[0], fr[1], l / L[-1], chain) * bd.Pos(*p)).position) for p, l in zip(pts, L)])
            if n in FREE_LOOPS:
                out[n] = (d, free_curve(out[n][1], _length(pts)))
    return out


def tube(d, pts):
    path = bd.Spline(*[bd.Vector(*p) for p in pts])
    sec = bd.Plane(origin=path @ 0, z_dir=path % 0) * bd.Circle(d / 2)
    try:
        return bd.sweep(sec, path=path)
    except Exception:                    # noqa: BLE001  a posed loop folded tighter than its own radius:
        n = max(8, int(path.length / (d / 2)))          # the same cable as a chain of capsules
        c = [path @ (i / n) for i in range(n + 1)]
        parts = [bd.Pos(*p) * bd.Sphere(d / 2) for p in c]
        parts += [bd.Solid.make_cylinder(d / 2, (b - a).length, bd.Plane(origin=a, z_dir=b - a))
                  for a, b in zip(c, c[1:]) if (b - a).length > 1e-6]
        return parts[0].fuse(*parts[1:])


def solids(q=(0,) * 8, table=None, chain=JOINTS):
    return {n: tube(d, p) for n, (d, p) in posed(q, table, chain).items()}


COL, PLUG_COL = bd.Color(0.08, 0.08, 0.09), bd.Color(0.85, 0.85, 0.80)


from functools import lru_cache


@lru_cache(maxsize=1)
def arm_clips():
    # The bonded feet are cut against the machined surfaces. No holes in
    # the hook web or the thin bearing cups. Dimensions are mm.
    stations = (
        ("drop abduction", -1, A.shoulder_bracket, (-47.36,113,443.68)),
        ("loop roll", 0, A.forearm, (-6.4,150.2,105)),
        ("loop roll", -1, A.wrist_link, (-14,132,68)),
        ("loop wrist", -1, A.hand, (-25.5,169,-57.5)),
        ("drop deviation", 0, A.wrist_link, (26,157,68)),
        ("gauge cable", 0, A.hand, (-45.1,200.9,-98.9)),
        ("gauge cable", -1, A.hook, (12,215,-121)),
    )
    clips = []
    for name, end, support, surface in stations:
        _, links, diameter, points = ARM[name]
        frame = links[0 if end == 0 else 1]
        centre, foot = bd.Vector(*points[end]), bd.Vector(*surface)
        loop = free_curve(points, _length(points))
        axis = (bd.Vector(*loop[1 if end == 0 else -2]) - centre).normalized()
        normal = (centre-foot).normalized()
        collar = bd.Plane(origin=centre, z_dir=axis)
        base = bd.Plane(origin=foot, z_dir=normal)
        stem = bd.Solid.make_cylinder(3, (centre-foot).length, base)
        pad = bd.Solid.make_cylinder(5, 5, bd.Plane(origin=foot-normal*2.5, z_dir=normal))
        solid = collar * bd.Cylinder(diameter/2+2, 5) + stem + pad
        solid -= collar * bd.Cylinder(diameter/2+.25, 30)
        solid -= collar * (bd.Pos(diameter/2,0,0) * bd.Box(diameter,1.5,8))
        solid -= support()
        assert solid.is_valid and len(solid.solids())==1, name
        clips.append((name + (" start" if end==0 else " end"), frame, solid))
    return clips


def assembly(q=(0,) * 8):
    out = []
    for n, s in solids(q).items():
        s.color, s.label = (bd.Color(0.85, 0.65, 0.10) if "gauge" in n else PLUG_COL if n.startswith("plug") else COL), n
        out.append(s)
    frames = _frames(q)
    for name, frame, clip in arm_clips():
        part = frames[frame] * clip
        part.label, part.color = "clip " + name, PLUG_COL
        out.append(part)
    return out


# ---- the legs and the waist (pelvis frame, the left leg; the right mirrored). Routes:
#  * out of the chest through its side plate's lower window (z 270..330): the bottom plate's four windows
#    are under the bay's boards, and its harness slot opens over the waist bearing with 8 mm to spare;
#  * the waist (z, +-45): a loop in the slab z 200..246 between the chest's skirt (r 83, z >= 228) and the
#    pelvis deck and ribs (z <= 192), to the top of the front rib;
#  * down in front of the rib and the deck (its round over the yaw drive reaches x 52) and under the deck
#    to the middle, then hip yaw and roll in one loop down between the legs (y 12, the right leg's at -12)
#    and in along the roll yoke's own axis to its centre hole (30 mm): on that axis neither yaw nor roll
#    brings the tilting yoke plate onto the cable -- the roll shaft's 18 mm bore ends inside the
#    pitch drive's 2 mm barrel clearance, so it is not used -- and through the pitch drive's 29 mm hollow
#    and the thigh's 29 mm hub hole to the thigh's outboard face;
#  * down the thigh, the knee in a loop on its outboard side in front, then the calf's front, where the two
#    ankle drives' boards are (no cable crosses the ankle: the foot has no sensor).
# Frames: 0 chest (turned by the waist), 1 pelvis, 2 hip yaw body, 3 roll body, 4 thigh, 5 calf.
from real import pelvis as P, thigh as T, calf as K, hip as H


def _about(rot):
    return lambda a: bd.Pos(0, P.HY, 0) * rot(a) * bd.Pos(0, -P.HY, 0)


LEG_CHAIN = (lambda a: bd.Rot(0, 0, -a),                       # chest -> pelvis: the waist undone
             lambda a: bd.Pos(H.XY, P.HY, 0) * bd.Rot(0, 0, a) * bd.Pos(-H.XY, -P.HY, 0),   # hip yaw: its axis at x XY
             _about(lambda a: bd.Rot(a, 0, 0)), _about(lambda a: bd.Rot(0, a, 0)),
             _about(lambda a: T.about_y(a, T.ZKN)))
LEG = {   # (2026-12-01) redrawn on the 0.85 legs (A10020 drives have an 8 mm cable hole only: nothing runs through them)
    "trunk chest leg": ("rigid", 0, TRUNK, [(-45, 74, 297), (-45, 86, 300), (-45, 102, 296), (-45, 102, 262), (-45, 102, 246)]),
    "CAN legs": ("rigid", 0, 6.0, [(55, 26, 282), (10, 60, 296), (-38, 76, 299), (-44, 84, 300)]),
    "loop waist": ("loop", (0, 1), TRUNK, uloop((-45, 102, 246), (-35, 79, 190), (-0.3, 1, 0.4), 124)),
    # over the ribs to the front, down in front of the deck to the front of the hip
    "trunk pelvis": ("rigid", 1, TRUNK, [(-35, 79, 190), (-12, 82, 201), (20, 82, 201), (50, 85, 192), (68, 100, 175),
                                         (72, 115, 150)]),
    # hip yaw and roll in one loop in front of the hip, to the rim of the pitch drive's flange (the roll yoke)
    "loop hip": ("loop", (1, 3), TRUNK, uloop((72, 115, 150), (12, 152, 74), (1, 0.3, -0.3), 210)),
    # the hip pitch: a clock-spring loop from the flange's rim to the thigh's outboard face near the pitch axis
    "loop hip pitch": ("loop", (3, 4), TRUNK, uloop((12, 152, 74), (30, 176, 20), (1, 1, 0.2), 110)),
    "trunk thigh": ("rigid", 4, TRUNK, [(30, 176, 20), (28, 176, -80), (22, 176, -200), (-20, 176, -270), (-48, 175, -310)]),
    "drop hip pitch": ("rigid", 3, DROP, [(12, 152, 74), (10, 128, 80), (0, 95, 74)]),
    "drop knee": ("rigid", 4, DROP, [(26, 176, -150), (46, 160, -200), (60, 140, -250)]),
    # the yaw drive: its sockets are on its side near the rear (vendor drawing), out through the socket's window
    "drop hip yaw": ("rigid", 1, DROP, [(50, 85, 192), (48, 70, 172)]),
    # the hip-roll drive rides the yaw link behind the hip: from the rear rib, round the deck behind the yaw axis,
    # a loop down to the yaw link's channel, back along the drive's sleeve to its rear cover
    "drop hip roll feed": ("rigid", 1, DROP, [(-35, 79, 190), (-60, 92, 186), (-92, 112, 175), (-100, 122, 160)]),
    "drop hip roll": ("loop", (1, 2), DROP, uloop((-100, 122, 160), (-112, 112, 95), (-1, 0.4, 0), 110)),
    "drop hip roll link": ("rigid", 2, DROP, [(-112, 112, 95), (-140, 110, 82), (-160, 106, 70)]),
    # the knee (0..125): from the thigh's outboard face behind the knee, under it, to the calf's front
    "loop knee": ("loop", (4, 5), TRUNK, uloop((-48, 175, -310), (45, 168, -375), (-0.2, 0.3, -1), 230)),
    "trunk calf": ("rigid", 5, TRUNK2, [(45, 168, -375), (80, 150, -395), (100, 120, -425)]),
    "drop ankle upper": ("rigid", 5, DROP, [(100, 120, -425), (95, 95, -395)]),
    "drop ankle lower": ("rigid", 5, DROP, [(100, 120, -425), (100, 128, -460)]),
}
# the waist drive (bus R3): from the right leg's trunk on the rib, round the bearing tube under its skirt to
# the tube's rear window (z 202..222), where its connector is; drawn on the right only (here its mirror)
WAIST = {"drop waist": ("rigid", 1, DROP, [(32, 80, 200), (-10, 80, 212), (-55, 60, 214), (-75, 25, 210)])}


# ---- the drives' sockets (vendor drawings, 2026-11-29): every drive takes its power + CAN on the rim of its
# rear cover, plugged in from the side. In the drive's own frame (z its axis toward the output face at z = 0):
# key: (rear face z, socket radius, socket centre in from the rear face, rear cover length)
SOCK = {"A13720": (-84.5, 50.0, 6.0, 11.5), "A10020": (-85.0, 47.0, 6.0, 12.0), "A10020s": (-60.0, 50.0, 4.75, 9.5),
        "A8112": (-53.0, 52.5, 8.0, 12.0),       # its 2 CAN + 2 power sockets on the side, near the rear (vendor drawing)
        "X15": (-90.0, 62.0, 4.5, 9.0),           # RMD-X15: its connector boss, the 9 mm out past the humerus plate
        "AKE90": (-54.5, 52.75, 5.5, 11.0),     # CubeMars DRV80-4830 board on the rear: XT60PW + GH1.25 at its edge
        "AK60": (-67.0, 28.5, 3.0, 6.0), "AK80": (-61.9, 0.0, 0.0, 8.0)}
PLUG_L, LEAD = 12.0, 16.0                   # plug body out of the socket, then a straight lead before the bend
# drop -> (table, frame, the drive's frame in the table's frame at the zero pose, key[, how]); the socket turns to
# face the way the drop comes in (the drive is turned on its bolt circle at assembly), or to how["dir"] where the
# probe (only free sides) says so; how["keep"] old points kept, how["via"] new ones before the lead
_HL = bd.Pos(0, P.HY, 0)
UP = (0, 0, 1)                  # the user's rule (2026-11-29): sockets face up where the cable comes from above
DRIVES = {
    "drop flexion": ("ARM", 0, A.loc((0, A.SY, A.ZS), (0, 1, 0), (1, 0, 0)), "A13720", {"dir": (-0.5, 0, 0.866)}),
    "drop abduction bracket": ("ARM", 1, A.loc((A.XO, A.ABD_Y, A.ZS), (-1, 0, 0)), "X15", {"dir": UP}),
    "drop rotation": ("ARM", 2, A.loc((0, A.ABD_Y, A.ROT_Z), (0, 0, -1)), "A13720", {"dir": (-0.5, 0.866, 0)}),
    "drop elbow": ("ARM", 3, A.loc((0, A.EY, A.ELB_Z), (0, -1, 0)), "X15", {"dir": (0.707, 0, 0.707)}),
    "drop roll": ("ARM", 4, A.loc((0, A.FY, A.FR_Z), (0, 0, -1)), "AK80", {"dir": (0, 1, 0)}),
    "drop wrist flexion": ("ARM", 5, A.loc((0, A.FX_Y, A.WZ), (0, -1, 0)), "AKE90", {"dir": UP}),
    "drop deviation": ("ARM", 6, A.loc((A.DXO, A.FY, A.WZ), (-1, 0, 0)), "AKE90", {"dir": (0, -0.5, 0.866)}),
    "drop finger": ("ARM", 7, A.loc((0, A.FO_Y, A.FZ), (0, 1, 0)), "AK60", {"dir": (-0.6, 0, 0.8)}),
    "drop hip yaw": ("LEG", 1, _HL * H.YAW, "A8112", {"dir": (0.72, -0.69, 0)}),
    "drop hip roll link": ("LEG", 2, _HL * H.ROLL, "A10020", {"dir": UP}),
    "drop hip pitch": ("LEG", 3, _HL * H.PITCH, "A10020", {"dir": (0.259, 0, 0.966)}),
    "drop knee": ("LEG", 4, _HL * T.KNEE, "A10020", {"dir": (0.95, 0, 0.3)}),
    "drop ankle upper": ("LEG", 5, bd.Pos(0, P.HY, T.ZKN) * H.loc((K.MU[0], K.YOU, K.MU[1]), (0, 1, 0), (1, 0, 0)), "AKE90",
                         {"dir": (0.259, 0, 0.966)}),
    "drop ankle lower": ("LEG", 5, bd.Pos(0, P.HY, T.ZKN) * H.loc((K.ML[0], K.YOL, K.ML[1]), (0, -1, 0), (1, 0, 0)), "AKE90",
                         {"dir": (0.5, 0, 0.866)}),
    "drop waist": ("WAIST", 1, bd.Pos(0, 0, P.ZW), "A8112", {"dir": (-1, 0, 0)}),
}


def socket(Lc, key, hints):
    """(socket face, plug end, lead end) of a drive at Lc, its socket turned toward the last of the points
    hints that is off its axis"""
    zr, r, dep, _ = SOCK[key]
    o = bd.Vector(*(Lc * bd.Pos(0, 0, 0)).position)
    u = bd.Vector(*(Lc * bd.Pos(0, 0, 1)).position) - o
    c = o + u * (zr + dep)
    for p in reversed(hints):
        h = bd.Vector(*p) - c
        h -= u * h.dot(u)
        if h.length > 10:
            break
    e = h.normalized()
    if r == 0.0:                         # on the rear face, 18 mm off the axis toward the cable, plugged in along it
        f = c + e * 18.0
        return tuple(f), tuple(f - u * PLUG_L), tuple(f - u * (PLUG_L + LEAD))
    return tuple(c + e * r), tuple(c + e * (r + PLUG_L)), tuple(c + e * (r + PLUG_L + LEAD))


def _plug_drives():
    """end every drop at its drive's socket: ... -> lead -> plug body (as thick as the rear cover allows) -> socket"""
    tables = {"ARM": ARM, "LEG": LEG, "WAIST": WAIST}
    for drop, (tn, fr, Lc, key, *how) in DRIVES.items():
        how = how[0] if how else {}
        tb = tables[tn]
        kind, f, d, pts = tb[drop]
        o = bd.Vector(*(Lc * bd.Pos(0, 0, 0)).position)
        face, end, lead = socket(Lc, key, [tuple(o + bd.Vector(*how["dir"]) * 500)] if "dir" in how else pts)
        if kind == "loop":                 # a drop that is a loop to its drive: it now ends at the lead
            if drop == "drop deviation":
                end = tuple(bd.Vector(*face) + (bd.Vector(*end)-bd.Vector(*face)) * (8/PLUG_L))
                lead = (lead[0]+10, lead[1]-9, lead[2]-12)
            tb[drop] = (kind, f, d, LOOP_DROPS[drop](lead))
            tb["lead " + drop[5:]] = ("rigid", fr, d, [lead, end])
        else:
            tb[drop] = (kind, f, d, pts[:how.get("keep", len(pts) - 1)] + how.get("via", []) + [lead, end])
        tb["plug " + drop[5:]] = ("rigid", fr, min(12.0, SOCK[key][3] - 1), [end, face])


def rear_boss(drop, r_out):
    """the boss a plate that carries a drive by its rear bolt ring needs (2026-11-29): the drive's rear cover
    stands 11-15 mm proud of the barrel's rear face, where the bolts are, so the plate reaches down round it
    to that face: a thin wall clear of the cover, a pad round each rear bolt (pads at most r_out), and a
    window where the drive's socket and plug come out. Table frame (that drop's), zero pose."""
    from real.encos import SPEC
    tn, fr, Lc, key, *_ = DRIVES[drop]
    sp = SPEC[key]
    L, (sr, sl) = sp["L"], sp["stub"]
    # light: a 3 mm wall just inside the bolt circle and a pad round each bolt (a full ring was 0.3 kg a drive)
    n, m, pcd = sp["rear"]
    ri = max(sr + 1.5, pcd / 2 - 5.5)
    zc = -L + sl / 2
    ring = bd.Pos(0, 0, zc) * (bd.Cylinder(ri + 3, sl) - bd.Cylinder(ri, sl + 1))
    from real.encos import rear_angles                # the vendor's (the A13720's are uneven)
    for a in map(math.radians, rear_angles(key)):
        ring += bd.Pos(pcd / 2 * math.cos(a), pcd / 2 * math.sin(a), zc) * bd.Cylinder(min(4.5, r_out - pcd / 2), sl)
    for a in map(math.radians, rear_angles(key)):
        ring -= bd.Pos(pcd / 2 * math.cos(a), pcd / 2 * math.sin(a), zc) * bd.Cylinder(m / 2 + 0.25, sl + 2)
    tb = {"ARM": ARM, "LEG": LEG, "WAIST": WAIST}[tn]
    end, face = (bd.Vector(*p) for p in tb["plug " + drop[5:]][3])
    e = (end - face).normalized()
    o = bd.Vector(*(Lc * bd.Pos(0, 0, 0)).position)
    u = bd.Vector(*(Lc * bd.Pos(0, 0, 1)).position) - o
    # (2026-12-01 machinability) the window runs the boss's full height: stopped at the plug it left a 0.2 mm wafer
    fz = (face - o).dot(u)
    a, b = zc - sl / 2, max(zc + sl / 2 + 1, fz + 8)               # from the rear face (the plate) out past the boss
    win = bd.Location(bd.Plane(origin=face + e * ((r_out - sr) / 2 + 1) + u * ((a + b) / 2 - fz), x_dir=e, z_dir=u)) * bd.Box(r_out - sr + 4, 24, b - a)
    return Lc * ring - win


LOOP_DROPS = {"drop deviation": lambda B: uloop((26, 157, A.FR_Z - 23), B, (0.3, -1, 0.3), 170.0)}
_plug_drives()


# ---- the AKE90-8 output encoders (encoders.py): readhead -> its node, node -> the drive drop's 48 V + CAN
# (4 mm). Wrist (arm frame, mm): the flexion head is in the wrist link's rib under the node; the deviation head in
# the hand plate, down its outer face to the hand's gauge node (which reads it)
from real import encoders as EN
_WZ, _YR = A.WZ, A.FX_Y + 1.0
ARM.update({
    "encoder cable wrist flexion": ("rigid", 5, GAUGE_W, EN.CABLE_WFL),
    "encoder cable deviation": ("rigid", 7, GAUGE_W, EN.CABLE_WDEV + [A.NODE_C]),
    "wrist node feed": ("rigid", 5, GAUGE_W, [(15, _YR + 3, _WZ + 58), (40, _YR + 2, _WZ + 57), (61, 301, -30)]),
})
# ankle (calf frame, moved to the pelvis frame): the upper head in the outboard plate straight up to the node
# by the knee; the lower one from the inboard plate forward between the drives, round the outboard plate's
# front edge (clear of both cranks' 50 mm reach) to the node; the node feeds off the calf trunk
_CF = (0.0, P.HY, T.ZKN)


def _cf(pts):
    return [(x + _CF[0], y + _CF[1], z + _CF[2]) for x, y, z in pts]


LEG.update({
    "encoder cable ankle U": ("rigid", 5, GAUGE_W, _cf(EN.CABLE_U)),
    "encoder cable ankle L": ("rigid", 5, GAUGE_W, _cf(EN.CABLE_L)),
    "ankle node feed": ("rigid", 5, GAUGE_W, _cf([(60, 44, -68), (55, 46, -50), (45, 46, -35)])),
})


# ---- in the chest (chest frame): the battery to the power board, and the three lidars to the switch
CHEST = {
    # 2 x 8 AWG + the BMS lead in one sleeve, from the pack's connector through the back plate's window (z 285..315)
    "battery": ("rigid", 0, 14.0, [(-98.5, 0, 300), (-90, 0, 300), (-80, 15, 300), (-70, 38, 299), (-64, 50, 297)]),
    # each Airy's one cable (Ethernet + power) from its mount block into the chest, to the switch
    "lidar front-up": ("rigid", 0, 7.0, [(95, 0, 358), (70, -15, 350), (30, -35, 335), (5, -45, 324)]),
    "lidar front-down": ("rigid", 0, 7.0, [(95, 0, 287), (70, -12, 292), (35, -30, 300), (13.5, -45, 312)]),
    "lidar back-up": ("rigid", 0, 7.0, [(-68, 0, 585), (-62, 0, 545), (-60, 0, 515), (-66, -8, 490), (-72, -20, 436), (-66, -35, 380), (-45, -45, 330),
                                        (-40, -45, 323.5)]),
}


def chest(waist=0.0):
    return {n: bd.Rot(0, 0, waist) * s for n, s in solids((0,), CHEST, JOINTS).items()}


def legs(q=(0,) * 5):
    """{name: solid} of both legs' cables and the waist drop, pelvis frame; q = (waist, yaw, roll, pitch, knee),
    the right leg at the same angles mirrored"""
    w = bd.Rot(0, 0, q[0])
    out = {}
    for n, s in {**solids(q, LEG, LEG_CHAIN), **solids(q, WAIST, LEG_CHAIN)}.items():
        s = w * s                       # the chain starts at the chest; the pelvis is the world
        if n not in WAIST:
            out[n + " L"] = s
        out[n + " R"] = bd.mirror(s, bd.Plane.XZ)
    return out


def leg_parts_world(q=(0,) * 7):
    """the left leg's parts and everything round them, pelvis frame, at (waist, yaw, roll, pitch, knee,
    ankle pitch, ankle roll)"""
    from real import torso as TO
    w, yaw, roll, pitch, knee, ap, ar = q
    out = {"pelvis": P.pelvis(), "waist act": P.waist_actuator(), "waist bearing": P.waist_bearing(),
           "yaw act": bd.Pos(0, P.HY, 0) * H.actuators()["yaw A8112"]}
    W = bd.Rot(0, 0, w)
    out.update({"chest": W * TO.chest(), **{"shoulder " + k: W * v for k, v in TO.shoulder_actuators().items()},
                **{n: W * (bd.Pos(*c) * bd.Box(*sz)) for n, (c, sz, _) in TO.bay().items()}})
    for body, ps in P.leg_parts(knee).items():
        m = P.place(body, yaw, roll, pitch)
        out.update({n: m * p for n, p in ps.items()})
    kn = P.place("pitch", yaw, roll, pitch) * T.about_y(knee, T.ZKN)
    out["knee lever"] = kn * T.knee_lever()
    cf = kn * bd.Pos(0, 0, T.ZKN)
    out.update({n: cf * a for n, a in K.actuators().items()})
    out["calf"] = cf * K.calf()
    cr = K.ankle_cranks(ap, ar)
    for k, M in (("U", K.MU), ("L", K.ML)):
        out["crank " + k] = cf * (bd.Pos(M[0], 0, M[1]) * bd.Rot(0, cr[k][0], 0) * bd.Pos(-M[0], 0, -M[1]) * K.crank(k))
        out["rod " + k] = cf * K.rod(cr[k][1], cr[k][2])
    out["cross"] = cf * (bd.Pos(K.AK[0], 0, K.AK[1]) * bd.Rot(0, ap, 0) * bd.Pos(-K.AK[0], 0, -K.AK[1]) * K.cross())
    out["foot"] = cf * (K.foot_pose(ap, ar) * K.foot())
    return out


# ---- slack. A loop is drawn at the zero pose with its slack; posed, the cable must never be pulled taut.
# Its TAUT length at a pose is the shortest way it can lie between its two ends: round the joint's axis
# outside the obstacle radius, on its own side, the angle between its ends wound on by the joint (a loop
# that wraps an axis gets tighter turning one way -- that is what this catches), or straight where it
# runs along the axis or crosses several joints near their axes. It must stay <= SLACK_MAX of its length.
SLACK_MAX = 0.85
# loop: (frame its axis is fixed in, axis point, axis direction, obstacle radius) at the zero pose
ARM_AXES = {"loop shoulder": (0, (0, 0, A.ZS), (0, 1, 0), 56.0),      # flexion (its end sits on the abduction axis)
            "drop abduction": (0, (0, 0, A.ZS), (0, 1, 0), 56.0),
            "loop rotation": (2, (0, A.ABD_Y, 0), (0, 0, 1), 91.0),
            "loop roll": (4, (0, A.FY, 0), (0, 0, 1), 0.0),
            "drop deviation": (5, (0, 0, A.WZ), (0, 1, 0), 0.0),
            "gauge cable": (7, (0, 0, A.FZ), (0, 1, 0), 0.0)}
LEG_AXES = {"loop waist": (0, (0, 0, 0), (0, 0, 1), 0.0),
            "drop hip roll": (1, (0, P.HY, 0), (0, 0, 1), 0.0),
            "loop knee": (4, (0, P.HY, T.ZKN), (0, 1, 0), 50.0)}


def _ends(q, table, chain, name):
    kind, (a, b), d, pts = table[name]
    return [bd.Vector(*(_blend(q, a, b, t, chain) * bd.Pos(*p)).position) for t, p in ((0.0, pts[0]), (1.0, pts[-1]))]


def _polar(q, chain, ax, p):
    """(axial, radius, angle) of p about a loop's axis at pose q"""
    fr, c, u, _ = ax
    T = _frames(q, chain)[fr]
    o = bd.Vector(*(T * bd.Pos(0, 0, 0)).position)
    c = bd.Vector(*(T * bd.Pos(*c)).position)
    u = (bd.Vector(*(T * bd.Pos(*u)).position) - o).normalized()
    x = (bd.Vector(*(T * bd.Pos(*_perp(ax[2]))).position) - o).normalized()
    v = p - c
    h = v.dot(u)
    w = v - u * h
    return h, w.length, math.atan2(u.cross(x).dot(w), x.dot(w))


def _perp(u):
    return (1, 0, 0) if abs(u[0]) < 0.9 else (0, 1, 0)


def _taut(q, table, chain, axes, name, steps=12):
    """the shortest length the loop can lie at pose q (see above)"""
    A0, B0 = _ends(q, table, chain, name)
    if name not in axes:
        return (B0 - A0).length
    ax = axes[name]
    # the angle from end to end the way the cable really goes round (its drawn points at the zero pose),
    # then carried on by the joint, walking the pose from zero in small steps
    z = tuple(0 for _ in q)
    th = [_polar(z, chain, ax, bd.Vector(*p))[2] for p in table[name][3]]
    dth = sum(math.remainder(b - a, 2 * math.pi) for a, b in zip(th, th[1:]))
    for k in range(1, steps + 1):
        qk = tuple(x * k / steps for x in q)
        pa, pb = _ends(qk, table, chain, name)
        d = _polar(qk, chain, ax, pb)[2] - _polar(qk, chain, ax, pa)[2]
        dth = d + 2 * math.pi * round((dth - d) / (2 * math.pi))
    hA, rA, _ = _polar(q, chain, ax, A0)
    hB, rB, _ = _polar(q, chain, ax, B0)
    L, prev = 0.0, None
    for i in range(41):
        t = i / 40
        r, th, h = max(ax[3], rA + (rB - rA) * t), dth * t, hA + (hB - hA) * t
        pnt = (r * math.cos(th), r * math.sin(th), h)
        L += math.dist(prev, pnt) if prev else 0.0
        prev = pnt
    return L


def slack_report(table, chain, axes, poses):
    """{loop: (its length, worst taut length, at which pose)}"""
    out = {}
    for n, (kind, fr, d, pts) in table.items():
        if kind != "loop":
            continue
        L0 = _length(pts)
        worst = max(((_taut(q, table, chain, axes, n), pn) for pn, q in poses.items()), key=lambda x: x[0])
        out[n] = (L0, *worst)
    return out


def check_legs(only=()):
    poses = {"zero": (0,) * 7, "stow": (0, 0, 0, 30, 0, 0, 0)}
    for i, (j, ends) in enumerate((("waist", (-45, 45)), ("yaw", (-45, 35)), ("roll", (-20, 45)), ("pitch", (-125, 30)),
                                   ("knee", (135,)), ("ankle pitch", K.PITCH_RANGE), ("ankle roll", K.ROLL_RANGE))):
        for a in ends:
            poses[f"{j} {a:+d}"] = tuple(a if k == i else 0 for k in range(7))
    poses.update({"pitch -125 knee 135": (0, 0, 0, -125, 135, 0, 0), "yaw 35 roll 45": (0, 35, 45, 0, 0, 0, 0),
                  "yaw -45 roll -20": (0, -45, -20, 0, 0, 0, 0), "knee 135 ankle -50": (0, 0, 0, 0, 135, -50, 0)})
    for pn, q in poses.items():
        if only and pn not in only:
            continue
        parts = leg_parts_world(q)
        cables = {n: s for n, s in legs(q[:5]).items() if n.endswith(" L")}
        cables.update({n + " (mirror)": bd.Rot(0, 0, q[0]) * s for n, s in solids(q[:5], WAIST, LEG_CHAIN).items()})
        hit = []
        for cn, s in cables.items():
            for on, o in parts.items():
                if A._bb_hit(s, o):
                    v = getattr(s & o, "volume", 0.0)
                    if v > 1.0:
                        hit.append((cn, on, round(v)))
        print(f"{pn:20s}", hit or "clear", flush=True)


ARM_POSES = {"zero": (0,) * 8, "hang": (-170, 10, 0, -20, 0, 0, 0, -30),
             **{f"{j} {a:+d}": tuple(a if k == i else 0 for k in range(8))
                for i, (j, ends) in enumerate((("flexion", (-170, 60)), ("abduction", (-12, 180)), ("rotation", (-70, 90)),
                                               ("elbow", (-100, 0)), ("roll", (-85, 85)), ("wrist flexion", (-25, 25)),
                                               ("deviation", (-30, 20)), ("finger", (-90, 20))))
                for a in ends},
             "flexion -170 abduction 180": (-170, 180, 0, 0, 0, 0, 0, 0), "flexion 60 abduction 180": (60, 180, 0, 0, 0, 0, 0, 0),
             "wrist -25 -30": (0, 0, 0, 0, 0, -25, -30, 0), "wrist 25 20": (0, 0, 0, 0, 0, 25, 20, 0),
             "wrist -25 20": (0, 0, 0, 0, 0, -25, 20, 0), "wrist 25 -30": (0, 0, 0, 0, 0, 25, -30, 0)}
LEG_POSES = {"zero": (0,) * 5, **{f"{j} {a:+d}": tuple(a if k == i else 0 for k in range(5))
                                  for i, (j, ends) in enumerate((("waist", (-45, 45)), ("yaw", (-45, 35)), ("roll", (-20, 45)),
                                                                 ("pitch", (-125, 30)), ("knee", (135,))))
                                  for a in ends},
             "yaw 35 roll 45": (0, 35, 45, 0, 0), "yaw -45 roll -20": (0, -45, -20, 0, 0),
             "yaw 35 roll -20": (0, 35, -20, 0, 0), "yaw -45 roll 45": (0, -45, 45, 0, 0)}


# loops through a hollow drive twist about their own axis instead: free (unclamped) length each side of
# the bore so the twist stays under a torsion-rated robot cable's 360 deg/m (igus chainflex CF ROBOT class)
TWIST = {"loop elbow": (110.0, 100.0), "loop hip pitch": (155.0, 150.0)}   # joint range (deg), free mm each side
TWIST_MAX = 360.0


def check_slack():
    ok = True
    for n, (rng, free) in TWIST.items():
        L = _length((ARM if n in ARM else LEG)[n][3]) + 2 * free
        rate = rng / (L / 1000.0)
        ok &= rate <= TWIST_MAX
        print(f"twist {n:17s} {rng:.0f} deg over {L:.0f} mm free (clamps {free:.0f} mm off the bore): {rate:.0f} deg/m"
              f"{'   <-- TOO MUCH' if rate > TWIST_MAX else ''}")
    for lbl, rep in (("arm", slack_report(ARM, JOINTS, ARM_AXES, ARM_POSES)),
                     ("legs", slack_report(LEG, LEG_CHAIN, LEG_AXES, LEG_POSES))):
        for n, (L0, Lt, pn) in rep.items():
            if n in TWIST:
                continue
            bad = Lt > SLACK_MAX * L0
            ok &= not bad
            print(f"{lbl:4s} {n:18s} length {L0:5.0f} mm, taut at most {Lt:5.0f} ({Lt / L0:4.2f}) at {pn}{'   <-- TOO SHORT' if bad else ''}")
    return ok


if __name__ == "__main__" and sys.argv[1:2] == ["slack"]:
    sys.exit(0 if check_slack() else 1)
if __name__ == "__main__" and sys.argv[1:2] == ["legs"]:
    check_legs(sys.argv[2:])
    sys.exit()
if __name__ == "__main__":
    from real import torso as TO
    POSES = {"zero": (0,) * 8, "hang": (-170, 10, 0, -20, 0, 0, 0, -30),
             **{f"{j} {a:+d}": tuple(a if k == i else 0 for k in range(8))
                for i, (j, ends) in enumerate((("flexion", (-170, 60)), ("abduction", (-12, 180)), ("rotation", (-70, 90)),
                                               ("elbow", (-100, 0)), ("roll", (-85, 85)), ("wrist flexion", (-25, 25)),
                                               ("deviation", (-30, 20)), ("finger", (-90, 20))))
                for a in ends}}
    body = {"chest": TO.chest(), **TO.shoulder_actuators(), **TO.lidars(), **TO.cage(),
            **{n: bd.Pos(*c) * bd.Box(*s) for n, (c, s, _) in TO.bay().items()}}
    names = ("bracket", "abd act", "upper arm", "rot act", "humerus", "elbow act", "forearm", "roll act",
             "wrist link", "wfl act", "gimbal", "dev act", "hand", "finger act", "hook")
    worst = []
    for pn, q in POSES.items():
        if sys.argv[1:] and pn not in sys.argv[1:]:
            continue
        arm = dict(zip(names, A.arm_assembly(*q)[:15]))
        hit = []
        for cn, s in solids(q).items():
            for on, o in {**body, **arm}.items():
                if A._bb_hit(s, o):
                    v = getattr(s & o, "volume", 0.0)
                    if v > 1.0:
                        hit.append((cn, on, round(v)))
        worst.append((pn, hit))
        print(f"{pn:16s}", hit or "clear")
    kids = assembly() + A.arm_assembly()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "STEP", "real", "harness_arm_L.step")
    bd.export_step(bd.Compound(children=kids), out)
