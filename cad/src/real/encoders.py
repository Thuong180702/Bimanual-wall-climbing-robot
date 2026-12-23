"""Output-side absolute encoders (2026-11-29; redrawn to RLS's catalogue parts 2026-12-02, user sign-off fix4-6).

The AKE90-8 (wrist flexion, deviation, ankle) is motor + 8:1 gearbox; its driver reads one 21-bit single-turn
encoder on the motor shaft, so after power-on its output is known only modulo 45 deg. The forearm roll's AK80-64
has one 14-bit motor encoder behind 64:1 (vendor page: "Number of encoder: 1"). The user's rule: every joint known
at power-on. So each of these joints gets an RLS AksIM-2 or AksIM-4 absolute encoder (an axially magnetised ring read across
an air gap by a readhead); at power-on the MCU picks the motor turn k that matches it and sets the driver's offset.

Kits (RLS data sheets MBD01_15 and MCD01_03):
    MB080SPL20BDNT00 + MRA080BC055DSE00  ring 55 / 80 x 2 (8 x M2.5 on 61.5); readhead a 97 deg arc R 32.2 .. 45, 5.2 thick,
                              ride height 0.2, mounting surface (its sensor side) at 2.85 from the ring's base,
                              4 x M2 on R 42.5; 20 bit.            -> wrist flexion, wrist deviation
    MC115SPM20BDNP00 + MRA115BC090BSH00 (RLS MCD01_03 pp. 5–6, 27–29): 8 x M2.5 on PCD 97,
                              4 x M2 on PCD 120 at 20 degree spacing. Mounting distance 2.85 +/-0.10.
                                                                    -> forearm roll
    MB022DCC17BGNL00 + MRA022HP008DMN00  ring 8 H6 on Ø8 r6 shaft / 21.5 x 5.4 (a hub); readhead a disc R 14.25, 6.2 thick, its
                              mounting face 6.3 from the ring's base, ride height 0.25; 17 bit.
                                                                    -> the upper ankle crank's stub, the ankle roll pin

The readhead mounts by its sensor side's outer band on a housing face that stands between it and the ring's
level (outside the ring's OD): that lip is drawn on the fixed / carrying part. A kit is placed by
(origin: on the axis in the plane of the ring's base, n: the axis from the ring toward the readhead,
c: the readhead's centre direction).
"""
import math
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cadgen import build123d as bd
from real import arm as A, calf as K

RING_COL, HEAD_COL = bd.Color(0.55, 0.12, 0.12), bd.Color(0.15, 0.50, 0.30)

# name: ring (r0, r1, thickness), readhead (r0, r1, arc deg, z0, z1 from the ring's base), mount face z, lip (r0, r1),
# ring screws (n, r, size), readhead screws (r, angles)
KIT = {
    "MB080": dict(ring=(27.5, 40.0, 2.0), head=(32.2, 45.0, 97.0, 2.2, 8.15), mount=2.85, lip=(40.5, 48.5),
                  ring_scr=(8, 30.75, 1.025), head_scr=(42.5, (-45.0, -15.0, 15.0, 45.0))),
    "BR115": dict(ring=(45.0, 57.5, 2.0), head=(48.0, 62.5, 65.0, 2.2, 8.35), mount=2.85, lip=(58.0, 62.5),
                  ring_scr=(8, 48.5, 1.025), head_scr=(60.0, (-30.0, -10.0, 10.0, 30.0))),
    # MB022: three M1.6 mounting screws on R12; the fourth land allows either handed installation.
    "MB022": dict(ring=(4.0, 10.75, 5.4), head=(0.0, 14.25, 360.0, 5.65, 12.8), mount=6.3, lip=(11.2, 14.5),
                  ring_scr=None, head_scr=(12.0, (45.0, 135.0, 225.0))),
}


def _loc(origin, n, c):
    return bd.Location(bd.Plane(origin=origin, x_dir=c, z_dir=n))


def _ann(r0, r1, z0, z1):
    s = bd.Pos(0, 0, (z0 + z1) / 2) * bd.Cylinder(r1, z1 - z0)
    return s - bd.Pos(0, 0, (z0 + z1) / 2) * bd.Cylinder(r0, z1 - z0 + 1) if r0 > 0 else s


def _sector(r0, r1, z0, z1, arc):
    """an annular sector centred on +x (local), arc in degrees"""
    s = _ann(r0, r1, z0, z1)
    if arc >= 359.0:
        return s
    h, R = math.radians(arc / 2), r1 + 5
    pts = [(0, 0)] + [(R / math.cos(h / 2) * math.cos(t), R / math.cos(h / 2) * math.sin(t)) for t in (-h, -h / 2, 0, h / 2, h)]
    wedge = bd.extrude(bd.Plane.XY.offset(z0 - 1) * bd.Polygon(*pts, align=None), amount=z1 - z0 + 2)
    return s & wedge


def ring(kit, origin, n, c):
    r0, r1, t = KIT[kit]["ring"]
    return _loc(origin, n, c) * _ann(r0, r1, 0.0, t)


def head(kit, origin, n, c):
    r0, r1, arc, z0, z1 = KIT[kit]["head"]
    shape = _sector(r0, r1, z0, z1, arc)
    if kit in ("MB080", "BR115"):
        # Only the sensing components protrude below the gold mounting lands.
        shape -= _ann(KIT[kit]["lip"][0], r1 + 1, z0 - 1, KIT[kit]["mount"])
    if kit == "MB022":
        # MBD01 assembly: only the sensor protrudes below the mounting plane.
        shape = _ann(4.25, r1, KIT[kit]["mount"], z1)
        shape += bd.Pos(-8.9, 0, (z0 + KIT[kit]["mount"]) / 2) * bd.Box(9, 12, KIT[kit]["mount"] - z0)
    return _loc(origin, n, c) * shape


def ring_holes(kit, origin, n, c, depth=6.0, phase=0.5):
    """the ring's screws into its carrier (tapped, behind the ring's base); phase: the first screw's angle in
    pitches (the ring's own clocking is free: the readhead reads it at any turn)"""
    k = KIT[kit]["ring_scr"]
    if not k:
        return None
    cnt, r, rr = k
    cut = None
    for i in range(cnt):
        a = 2 * math.pi * (i + phase) / cnt
        s = bd.Pos(r * math.cos(a), r * math.sin(a), -depth / 2) * bd.Cylinder(rr, depth)
        cut = s if cut is None else cut + s
    return _loc(origin, n, c) * cut


def housing(kit, origin, n, c, z_end, wall=3.0, gap=0.5, room_end=None):
    """(add, cut) for the readhead's housing on the carrying part: the lip (its face at the mounting plane, from
    `gap` over the ring's base), a wall round the readhead out to z_end, the readhead's room (to room_end: run it into
    the next cut rather than leave a wafer) and its screws"""
    k = KIT[kit]
    r0, r1, arc, z0, z1 = k["head"]
    l0, l1 = k["lip"]
    arc_h = min(arc + 16.0, 360.0)
    add = _sector(l0, r1 + 0.5 + wall, gap, k["mount"], arc_h) + _sector(r1 + 0.5, r1 + 0.5 + wall, gap, z_end, arc_h)
    if z_end > z1 + 0.4:                                   # past the readhead the wall steps in onto the cup it stands on
        add += _sector(r1 - 1.0, r1 + 0.5 + wall, z1 + 0.4, z_end, arc_h)
    cut = _sector(r0 - 0.5 if r0 else 0.0, r1 + 0.5, k["mount"], room_end or z1 + 0.4, arc + 4.0)
    hr, angs = k["head_scr"]
    for a in angs:
        t = math.radians(a)
        cut += bd.Pos(hr * math.cos(t), hr * math.sin(t), (gap + k["mount"]) / 2 - 2.0) * bd.Cylinder(0.8, k["mount"] - gap + 4.0)
    if kit == "BR115":
        # MCD01 underside components between the mounting lands. Both sides
        # clear the same purchased PCB on a mirrored wrist.
        for a in (-20.0, 20.0):
            cut += bd.Rot(0, 0, a) * _sector(47.5, 63.1, 1.9, 3.2, 15.0)
        cut += _sector(47.5, 57.9, 1.9, 3.2, 66.0)
        # (2026-12-23) the readhead (r 48 .. 62.5) goes in from the ring's side: down 7 mm inboard, where the lip
        # (r 58 ..) leaves it room, then out under the lip; 1.5 mm past it at the back for the floor's R3
        z1r = room_end or z1 + 0.4
        cut += _sector(r0 - 0.5, r1 + 1.5, k["mount"], z1r, arc + 4.0)
        for d in (3.5, 7.0):
            s = bd.Pos(-d, 0, 0) * _sector(r0 - 0.5, r1 + 0.5, gap, z1r, arc + 4.0)
            cut += s - _ann(57.9, r1 + 9, gap - 1, k["mount"])
    if kit == "MB080":
        for a in (-30.0, 30.0):
            cut += bd.Rot(0, 0, a) * _sector(31.7, 45.5, 1.9, 3.2, 23.0)
    L = _loc(origin, n, c)
    return L * add, L * cut


# ---- placements -------------------------------------------------------------------------------------------------
# wrist flexion: the ring on the gimbal side plate's outboard face (turns), the readhead in the wrist link's cup
# between it and the RB5013 (A.FB0 = that face + 9.4), up
WFL = ("MB080", (0.0, A.GY0 + A.GY_T, A.WZ), (0, 1, 0), (0, 0, 1))
# deviation: the ring on the hand's back plate's front face (turns), the readhead in the gimbal's cup behind the
# RB5013 (fixed), up (the finger's body is below)
WDEV = ("MB080", (A.HB[1], A.FY, A.WZ), (1, 0, 0), (0, 0, 1))
# forearm roll: the ring under the forearm's sleeve (fixed, its base the sleeve's underside FR_Z + 1), the readhead in
# the wrist link's top plate (turns with the roll), toward +y (the flexion flange side, where the plate is solid)
ROLL = ("BR115", (0.0, A.FY, A.FR_Z + 1.0), (0, 0, -1), (0, 1, 0))
# ankle (2026-12-02, after the sweep: a cap on the cross's +y pitch pin met the upper rod at pitch -50 / -40, one on
# its front roll pin the lower drive): the UPPER CRANK's angle at its stub's end, the readhead in a cap on the upper
# support plate's outer face (|y| 81.5, outboard, nothing past it), and the ankle ROLL at the cross's rear (-x) roll
# pin, the readhead in a cap on the foot yoke's rear cheek. The MCU solves the pitch from (crank U, roll) with
# calf.ankle_cranks (crank U grows with pitch, ratio ~1.45) and gets crank L from it.
ANK_U = ("MB022", (K.MU[0], K.AS_Y[1] + 0.5, K.MU[1]), (0, 1, 0), (0, 0, 1))
ANK_R = ("MB022", (-K.RB[1] - 0.5, 0.0, K.AK[1]), (-1, 0, 0), (0, 0, 1))
CAP = dict(wall=(14.75, 17.0), end=(14.5, 16.5), flange_t=3.0, screw_angles=(90.0, 210.0, 330.0))
# (flange radius, screw-circle radius). The crank support has a 6004 bore of radius 21.
CAP_FOOT = (22.0, 19.5)
CAP_CRANK = (26.5, 24.0)


def cap(origin, n, c, flange=CAP_FOOT):
    """MB022 open-backed housing, seated 0.5 mm below the ring base; axial PCB and plug access"""
    w0, w1 = CAP["wall"]
    f1, r = flange
    ft = CAP["flange_t"]
    k = KIT["MB022"]
    # Axial access for the PCB, its screws and vertical plug. Four identical
    # lands accept the same three-hole PCB in either hand of the assembly.
    s = _ann(w0, w1, -0.5, CAP["end"][1]) + _ann(w1 - 0.5, f1, -0.5, ft - 0.5)
    for a in (45, 135, 225, 315):
        s += bd.Rot(0, 0, a) * _sector(10.95, w0 + 0.2, 1.0, k["mount"], 18)

    for a in CAP["screw_angles"]:
        t = math.radians(a)
        s -= bd.Pos(r * math.cos(t), r * math.sin(t), ft / 2 - 0.5) * bd.Cylinder(1.2, ft + 1)
    hr, hangs = k["head_scr"]
    for a in (*hangs, 315):
        t = math.radians(a)
        s -= bd.Pos(hr * math.cos(t), hr * math.sin(t), (1.0 + k["mount"]) / 2) * bd.Cylinder(0.625, k["mount"])
    return _loc(origin, n, c) * s


def cap_holes(origin, n, c, flange=CAP_FOOT, depth=6.0):
    """the cap's 3 x M2 into the face it sits on (tapped)"""
    _, r = flange
    cut = None
    for a in CAP["screw_angles"]:
        t = math.radians(a)
        q = bd.Pos(r * math.cos(t), r * math.sin(t), -0.5 - depth / 2) * bd.Cylinder(0.8, depth)
        cut = q if cut is None else cut + q
    return _loc(origin, n, c) * cut


# the nodes (STM32G0 + CAN, 48 V -> 3.3 V buck) read the readheads over SPI / SSI: the wrist's three (flexion,
# deviation, roll), the ankle's two (pitch, roll)
YR = A.FX_Y + 1.0                                                    # the flexion drive's ring face
WRIST_NODE = ((0.0, YR + 3.0, A.WZ + 55.0), (30.0, 6.0, 20.0))      # on the plate's outboard face, over the drive
ANKLE_NODE = ((60.0, 44.0, -78.0), (22.0, 6.0, 20.0))               # outboard of the plate, past the crank's reach

# readhead cables (drawn by harness.py, look only), to their nodes
_ys = A.GY0 + A.GY_T
CABLE_WFL = [(0.0, _ys + 5.0, A.WZ + 49.0), (0.0, _ys + 7.0, A.WZ + 58.0), (0.0, YR + 3.0, A.WZ + 64.0)]
CABLE_WDEV = [(A.HB[1] + 5.0, A.FY, A.WZ + 49.0), (A.HB[1] + 5.0, A.GY0 + 4.0, A.WZ + 49.0), (0.0, _ys + 7.0, A.WZ + 58.0)]
CABLE_U = [(K.MU[0], K.AS_Y[1] + 9.0, K.MU[1] + 16.5), (K.MU[0] + 10.0, 84.0, -95.0), (55.0, 60.0, -85.0), (55.0, 47.0, -82.0)]
CABLE_L = [(-K.RB[1] - 9.0, 0.0, K.AK[1] + 16.5), (-40.0, 0.0, -290.0), (-40.0, 40.0, -240.0), (70.0, 44.0, -180.0), (60.0, 44.0, -88.0)]


def wrist():
    """{name: (arm frame index, solid, colour)}: 4 forearm, 5 wrist link, 6 gimbal, 7 hand"""
    c, s = WRIST_NODE
    return {"encoder ring wrist flexion": (6, ring(*WFL), RING_COL),
            "encoder head wrist flexion": (5, head(*WFL), HEAD_COL),
            "encoder ring deviation": (7, ring(*WDEV), RING_COL),
            "encoder head deviation": (6, head(*WDEV), HEAD_COL),
            "encoder ring forearm roll": (4, ring(*ROLL), RING_COL),
            "encoder head forearm roll": (5, head(*ROLL), HEAD_COL),
            "wrist encoder node": (5, bd.Pos(*c) * bd.Box(*s), HEAD_COL)}


def ankle():
    """{name: (solid, colour)}, calf frame at the neutral ankle (the crank ring turns with the upper crank, the roll
    ring with the cross, the roll readhead and cap with the foot)"""
    c, s = ANKLE_NODE
    return {"encoder ring ankle crank U": (ring(*ANK_U), RING_COL), "encoder head ankle crank U": (head(*ANK_U), HEAD_COL),
            "encoder cap ankle crank U": (cap(*ANK_U[1:], flange=CAP_CRANK), bd.Color(0.78, 0.80, 0.83)),
            "encoder ring ankle roll": (ring(*ANK_R), RING_COL), "encoder head ankle roll": (head(*ANK_R), HEAD_COL),
            "encoder cap ankle roll": (cap(*ANK_R[1:]), bd.Color(0.78, 0.80, 0.83)),
            "ankle encoder node": (bd.Pos(*c) * bd.Box(*s), HEAD_COL)}
