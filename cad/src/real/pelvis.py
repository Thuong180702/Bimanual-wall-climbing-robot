"""Pelvis and waist of the real robot.

Pelvis frame (mm): origin midway between the hip centres, x forward, y left, z up; the hip
centres at y = +-100 (locked spec 3.1), the hip-yaw axes through them.

The pelvis (2026-11-30: 4 bolted parts, pelvis_parts(); the one-piece drawing kept as pelvis_one_piece) is a 15 mm deck on the two hip-yaw actuators' top faces (A8112: 8 x M4 on 97),
each actuator in a short socket skirt, and carries the waist: an ENCOS A8112 (90 N.m; the
AK60-39 had the torque but its output bearing not the ~120-300 N.m tilt of a ~50 kg upper
body walking / landing) on a pedestal, inside a tube that holds the inner ring of a crossed
roller bearing (RB12016 class: 120 x 150 x 16) whose outer ring the chest carries, so the
tilt goes through the bearing and the actuator only turns the chest. The pedestal is a
40 mm column up to z 190: below that the hip-roll actuators pass within ~45 mm of the middle
when a hip turns 35 deg toe-out. Behind the
hips the deck is cut back to x = -15: the hip-roll actuators ride round the yaw axes there
(r 65..160 from each axis, z up to 202) and at 35 deg toe-out reach 24 mm from the middle.
"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cadgen import build123d as bd
from real.cnc import machined
from cadgen import read_step
from real.hip import C, R, hull, AL7075, ZY, YB, YB_Z0, XY
from real.encos import SPEC
BACK = -SPEC["A8112"]["back"]           # 51: the A8112's rear bolt face behind its output face (vendor STEP)
COVER = SPEC["A8112"]["stub"][0] + 1.0  # 45.4: 1 mm round its rear cover (r 44.4, 2 mm proud)
YB_R = 57.75                            # the yaw socket's 6 x M4 into the deck (r; was 52.5, inside the drive's r 52.5)

HY = 100.0                              # hip centres
ZD0, ZD1 = ZY + 53.0, ZY + 68.0          # deck: on the yaw actuators' top faces (z 163) .. 178
XF, XB = 36.0, XY                       # deck front edge, bridge rear edge (2026-12-01: the yaw axes at x -40;
                                        # the roll drives now ride at hip height, under the deck)
ZP1 = 196.0                             # waist pedestal top = the A8112's rear face
ZW = ZP1 + 53.0                         # waist output face (249)
BR = (60.0, 75.0, 228.0, 244.0)         # waist bearing: inner / outer radius, z bottom / top


def waist_actuator(vendor=False):
    """ENCOS A8112, output up, rear face on the pedestal"""
    from real.encos import body
    return bd.Pos(0, 0, ZW) * body("A8112")


def waist_bearing():
    r0, r1, z0, z1 = BR
    return bd.Pos(0, 0, (z0 + z1) / 2) * (bd.Cylinder(r1, z1 - z0) - bd.Cylinder(r0, z1 - z0))


def _ring(n, pcd, x, y, r, z0, z1, a0=0.0):
    cut = None
    for i in range(n):
        a = math.radians(a0 + 360.0 * i / n)
        c = bd.Pos(x + pcd / 2 * math.cos(a), y + pcd / 2 * math.sin(a), (z0 + z1) / 2) * bd.Cylinder(r, z1 - z0)
        cut = c if cut is None else cut + c
    return cut


# ---- the pelvis as 4 bolted parts (2026-11-30, the user's calls: no big block milled hollow, no small pieces)
#   deck: the 15 mm deck with its two ribs milled on it (one 2.5D part, ribs up, pockets from below); the ribs
#       stop short of the pedestal's flange (|y| >= 56), each side's hip load reaching the pedestal through them
#   pedestal: column + top flange + the bearing tube + the waist drive's boss, one turned part, 6 x M5 up
#       from under the deck (heads counterbored) into its column wall: the deck is only x -15..36 there
#   yaw sockets: the skirt round each yaw drive's top and the boss round its rear cover, one turned part each,
#       clamped between the drive and the deck by the drive's own 8 x M4 (long bolts through the deck)
#   waist bearing nut: a ring nut (M120 x 1.5, on the tube's top above the bearing) clamps the bearing's inner race
#       down on the tube's shoulder; locked by a radial grub screw on a brass pad
TP_R = 48.5                            # the waist drive's torque pins (in its rear holes 0 / 180 deg, r 48.5)
# (2026-11-30) the hip-yaw drives float too: the yaw bearing (hip.YB) carries each leg, the drive only turns it.
# Two torque pins (ISO 7379 5, its rear holes at 0 / 180 deg, radial slots through the socket and the deck, heads
# 1 mm over the deck), its rear cover and rear face 1 mm clear; the socket now bolted to the deck on its own
# (6 x M4 on r 52.5, clear of the deck's pockets and the drive's socket window on either leg), its skirt run
# down to carry the bearing's inner ring (shoulder over it, a ring nut M114 x 1 under it)
YAW_PINS = (0.0, 180.0)
YAW_BOLTS = (20.0, -20.0, 120.0, -120.0, 160.0, -160.0)
RIB_X = (XB, XF - 7.0)                  # the ribs' rear faces (x)
TUBE_TOP = BR[3] + 7.0                  # the bearing tube runs 7 mm over the bearing for the nut's thread (z 251)
NUT = (60.0, 67.0, 6.0)                 # ring nut: inner r (thread), outer r (under the waist ring's shoulder r 71), height
RIB_Z1 = 192.0
RIB_Y0 = 56.0                           # the ribs start outside the pedestal's top flange (r 55)
PED_BOLTS = (35, -35, 65, -65, 105, -105)   # deg, M5 on r 34 (the column wall r 28..40), all on the deck
#                                           (2026-12-03: 25 -> 35: those counterbores left 0.7 mm to the deck's front face)


@machined
def pelvis_parts():
    """{name: solid} of the bolted pelvis, pelvis frame"""
    from real import harness as HN
    out = {}
    outline = C(XY, HY, 63) + C(XY, -HY, 63) + R(XB, XF, -HY, HY)          # r 63: 3 mm outside the yaw M4 (r 57.75)
    deck = bd.extrude(bd.Plane.XY.offset(ZD0) * outline, amount=ZD1 - ZD0)
    try:
        deck = bd.fillet(deck.edges().filter_by(bd.Axis.Z), 8)
    except Exception:                    # noqa: BLE001
        pass
    for sy in (HY, -HY):
        deck -= bd.Pos(XY, sy, (ZD0 + ZD1) / 2) * bd.Cylinder(16, ZD1 - ZD0 + 2)
        deck -= bd.Pos(XY, sy, ZD0 + 0.5) * bd.Cylinder(COVER, 1.01)               # 1 mm over the drive's rear cover
    for sy in (HY, -HY):
        deck -= bd.Pos(XY, sy, ZD1 - 2.0) * bd.Cylinder(42, 4)
    # the ribs, milled on: from the pockets' floor (z 169) up to 192, |y| 56 .. 120
    zr0 = ZD1 - 9
    for x in RIB_X:
        for sg in (1, -1):
            deck += bd.Pos(x + 3.5, sg * (RIB_Y0 + HY + 20) / 2, (zr0 + RIB_Z1) / 2) * bd.Box(7, HY + 20 - RIB_Y0, RIB_Z1 - zr0)
    for sy in (HY, -HY):                                                      # the connectors through the ribs too
        deck -= bd.Pos(XY, sy, (ZD0 + RIB_Z1) / 2) * bd.Cylinder(16, RIB_Z1 - ZD0 + 2)
        for a in YAW_BOLTS:                                                   # the socket's 6 x M4
            r = math.radians(a)
            deck -= bd.Pos(XY + YB_R * math.cos(r), sy + YB_R * math.sin(r), (ZD0 + ZD1) / 2) * bd.Cylinder(2.25, ZD1 - ZD0 + 2)
        for a in YAW_PINS:                                                    # the torque pins' slots
            deck -= bd.Pos(XY, sy, 0) * bd.Rot(0, 0, a) * bd.Pos(48.5, 0, (ZD0 + ZD1) / 2) * bd.Box(9.0, 5.02, ZD1 - ZD0 + 2)
    # pedestal: column (12 mm wall) + top flange + bearing tube + the seat shoulder + the drive's boss
    ped = bd.Pos(0, 0, (ZD1 + 190) / 2) * bd.Cylinder(40, 190 - ZD1)
    ped += bd.Pos(0, 0, (190 + ZP1) / 2) * bd.Cylinder(55, ZP1 - 190)
    ped += bd.Pos(0, 0, (ZP1 - 1 + TUBE_TOP) / 2) * (bd.Cylinder(BR[0], TUBE_TOP - ZP1 + 1) - bd.Cylinder(54.5, TUBE_TOP - ZP1 + 1))
    ped += bd.Pos(0, 0, BR[2] - 2) * (bd.Cylinder(BR[0] + 4, 4) - bd.Cylinder(BR[0] - 1, 4))
    # (2026-12-01 machinability) no rear boss: the A8112's cover is 2 mm, its 2 mm boss less the recess left 1 mm wafers
    nut = bd.Pos(0, 0, BR[3] + NUT[2] / 2) * (bd.Cylinder(NUT[1], NUT[2]) - bd.Cylinder(NUT[0], NUT[2]))
    for i in range(4):                                                        # spanner slots
        nut -= bd.Rot(0, 0, 90 * i) * bd.Pos(NUT[1], 0, BR[3] + NUT[2] - 1.5) * bd.Box(6, 5, 3.01)
    out["waist bearing nut"] = nut
    ped -= bd.Pos(0, 0, (ZD1 + 190) / 2) * bd.Cylinder(28, 190 - ZD1 + 0.01)
    # (2026-11-30) the waist drive FLOATS: the RB12016 carries the chest's tilt and weight, the drive only turns it.
    # Its rear cover 1 mm over the flange, its rear face 1 mm over the pads, and two shoulder bolts (ISO 7379 5,
    # M4) in two of its rear holes run in radial slots through pad and flange: they take the torque as a couple
    # and leave it free to follow its output radially (along the slots), axially and in tilt. (Bolted rigid it
    # was a second bearing beside the RB12016; and the old 8 x M4 here sat at 22.5 deg, off the drive's holes.)
    ped -= bd.Pos(0, 0, ZP1 - 0.5) * bd.Cylinder(COVER, 1.01)                 # under the rear cover
    for a in (0.0, 180.0):
        ped -= bd.Rot(0, 0, a) * bd.Pos(TP_R, 0, (189 + ZW - BACK) / 2) * bd.Box(9.0, 5.02, ZW - BACK - 189 + 1)
    ped -= bd.Pos(0, 0, ZP1 - 3) * bd.Cylinder(30, 8)                         # its connectors
    for i in range(6):                                                        # tube windows, the rear one the harness exit
        t = math.radians(60 * i + 180)
        pl = bd.Plane(origin=(57 * math.cos(t), 57 * math.sin(t), 212), x_dir=(-math.sin(t), math.cos(t), 0), z_dir=(math.cos(t), math.sin(t), 0))
        ped -= bd.extrude(pl * bd.RectangleRounded(40, 20, 6), amount=8, both=True)
    ped -= bd.Pos(-57, 0, 203.5) * bd.Box(12, 24, 17)
    for d in PED_BOLTS:
        a = math.radians(d)
        x, y = 34 * math.cos(a), 34 * math.sin(a)
        ped -= bd.Pos(x, y, ZD1 + 5) * bd.Cylinder(2.1, 10)                   # tapped M5
        deck -= bd.Pos(x, y, (ZD0 + ZD1) / 2) * bd.Cylinder(2.75, ZD1 - ZD0 + 2)
        deck -= bd.Pos(x, y, ZD0 + 2.75) * bd.Cylinder(4.5, 5.5)               # the head's counterbore
    out["waist pedestal"] = ped
    pins = None
    for a in (0.0, 180.0):                                                    # shoulder 5 x 18, M4 into the drive, head under
        q = bd.Rot(0, 0, a) * (bd.Pos(TP_R, 0, (189 + ZW - BACK) / 2) * bd.Cylinder(2.5, ZW - BACK - 189)
                               + bd.Pos(TP_R, 0, 187.5) * bd.Cylinder(4.0, 3.0))
        pins = q if pins is None else pins + q
    out["waist torque pins"] = pins
    # yaw sockets: skirt (down to the bearing) + a flange on the deck
    zb1 = YB_Z0 + YB[2]                                                       # the bearing's top face (127)
    ring = lambda r0, r1, z0, z1, sy: bd.Pos(XY, sy, (z0 + z1) / 2) * (bd.Cylinder(r1, z1 - z0) - bd.Cylinder(r0, z1 - z0))
    pins = None
    for s, sy in (("L", HY), ("R", -HY)):
        sk = ring(54, 59, ZY + 30, ZD0, sy) + ring(53.5, YB[0], ZY + 0.5, ZY + 30.5, sy) + ring(53.5, 61, zb1, zb1 + 4, sy)
        # (2026-12-01) no rear boss: the A8112's rear cover is 2 mm (vendor STEP), the deck's recess takes it
        sk += ring(53.5, 62, ZD0 - 8, ZD0, sy)                                # flange on the deck, outside the drive (r 52.5)
        sk -= ring(43.5, 53.2, ZD0 - (53 - BACK) - 0.1, ZD0 - (53 - BACK) + 1, sy)   # 1 mm over the drive's rear face
        for a in YAW_BOLTS:
            r = math.radians(a)
            sk -= bd.Pos(XY + YB_R * math.cos(r), sy + YB_R * math.sin(r), ZD0 - 4) * bd.Cylinder(1.65, 8.2)   # tapped M4
        for a in YAW_PINS:
            sk -= bd.Pos(XY, sy, 0) * bd.Rot(0, 0, a) * bd.Pos(48.5, 0, ZD0 - 6) * bd.Box(9.0, 5.02, 14)
            zf = ZD0 - (53 - BACK)                                            # the drive's rear face
            q = bd.Pos(XY, sy, 0) * bd.Rot(0, 0, a) * (bd.Pos(48.5, 0, (zf + ZD1 + 1) / 2) * bd.Cylinder(2.5, ZD1 + 1 - zf)
                                                     + bd.Pos(48.5, 0, ZD1 + 2.5) * bd.Cylinder(4.0, 3.0))
            pins = q if pins is None else pins + q
        nut = ring(YB[0], 61, ZY + 0.5, YB_Z0, sy)                             # M114 x 1 ring nut under the inner ring
        for i in range(4):
            nut -= bd.Pos(XY, sy, 0) * bd.Rot(0, 0, 45 + 90 * i) * bd.Pos(61, 0, ZY + 1.5) * bd.Box(5, 5, 2.01)
        out["yaw bearing nut " + s] = nut
        t = math.atan2(-0.69 * (1 if sy > 0 else -1), 0.72)                  # the drive's socket window, front-inner
        sk -= bd.Location(bd.Plane(origin=(XY + 52.0 * math.cos(t), sy + 52.0 * math.sin(t), 154.5),
                                   x_dir=(math.cos(t), math.sin(t), 0), z_dir=(0, 0, 1))) * bd.Box(22, 22, 17)
        out["yaw socket " + s] = sk
    out["yaw torque pins"] = pins
    out["deck"] = deck
    return out


def pelvis():
    """the bolted pelvis as one shape (masses, clearances); its parts: pelvis_parts()"""
    return bd.Compound(list(pelvis_parts().values()))


def leg_parts(knee=0.0):
    """the left leg's parts by body, in its leg frame at zero pose (the calf: calf.py, its own frame)"""
    from real import hip as H, thigh as T
    acts, brg = H.actuators(), H.bearings()
    return {"yaw": {"yaw link": H.yaw_link(), "roll act": acts["roll A10020"], "roll RB7013": brg["roll RB7013"]},
            "roll": {"roll yoke": H.roll_yoke(), "roll hub": H.ROLL * H.cartridge_hub(), "pitch act": acts["pitch A10020"],
                     "pitch RB7013": brg["pitch RB7013"]},
            "pitch": {"thigh": T.thigh(), "pitch hub": H.PITCH * H.cartridge_hub(), "knee act": T.actuator(), "knee RB7013": T.bearing()}}


def place(body, yaw, roll, pitch):
    """left leg at (yaw + toe out, roll + out, pitch + thigh back) into the pelvis frame; the yaw turns about its
    own axis, 40 mm behind the hip centre"""
    m = bd.Pos(XY, HY, 0) * bd.Rot(0, 0, yaw) * bd.Pos(-XY, 0, 0)
    if body in ("roll", "pitch"):
        m = m * bd.Rot(roll, 0, 0)
    if body == "pitch":
        m = m * bd.Rot(0, pitch, 0)
    return m


if __name__ == "__main__":
    from real import hip as H
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "STEP", "real")
    pv, wa = pelvis(), waist_actuator()
    yaw_act = {s: bd.Pos(0, sy, 0) * H.actuators()["yaw A8112"] for s, sy in (("L", HY), ("R", -HY))}
    print("pelvis: valid %s, %.0f g" % (pv.is_valid, pv.volume * AL7075))
    for n, a in list(yaw_act.items()) + [("waist", wa)]:
        print("  pelvis vs %s actuator: %.1f mm3" % (n, (pv & a).volume))
    fixed = {"pelvis": pv, "waist act": wa, "waist bearing": waist_bearing()}
    print("  pelvis solids %d; pelvis vs bearing %.1f mm3" % (len(pv.solids()), (pv & waist_bearing()).volume))
    parts = leg_parts()
    bb = {k: {n: p.bounding_box() for n, p in v.items()} for k, v in parts.items()}
    hits = {}
    for yaw in (-45, -25, 0, 20, 35):
        for roll in (-20, 0, 20, 45):
            for pitch in (-110, -100, -70, -40, 0, 30):
                for body, ps in parts.items():
                    if body == "yaw" and (roll, pitch) != (0, 0):
                        continue
                    m = place(body, yaw, roll, pitch)
                    for n, p in ps.items():
                        q = m * p
                        for fn, f in fixed.items():
                            v = q & f
                            vol = getattr(v, "volume", 0.0)
                            if vol > 0.5:
                                k = (n, fn)
                                hits.setdefault(k, []).append((yaw, roll, pitch, round(vol)))
    print("leg vs pelvis sweep (yaw, roll, pitch, mm3):")
    for k, v in hits.items():
        print("  ", k, len(v), v[:6])
    if not hits:
        print("   clear")
    pv.label, pv.color = "pelvis", bd.Color(0.78, 0.80, 0.83)
    pass
