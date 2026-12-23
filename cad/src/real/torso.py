"""Torso (chest) of the real robot, on the waist.

Pelvis frame (mm, pelvis.py): origin midway between the hip centres, x forward, y left, z up.
The waist A8112's output face at z 249; the shoulder-flexion axes (y) at z 436, their outputs
at y = +-89 (two ENCOS A10020 whose bodies fill the top of the chest, as v2's SH_Y).

The chest frame (2026-11-30: 9 bolted parts, chest_parts(); was one 7075 block): two milled side frames carrying the shoulder actuators by their
output-side rings (10 x M4 on 116.5), a bottom plate on the waist flange with the skirt that
holds the waist bearing's outer ring, a top plate over the shoulder actuators, a front plate
carrying two lidars, a full-height back plate that docks the battery. Inside, on the bottom
plate: Jetson Orin NX + carrier, the MTi-630 IMU on the centre line, the two STM32H723 motor
controllers (MCU L: the left arm and leg, MCU R: the right ones and the waist; 3 FDCAN each) over the 12 V board and its DC-DC brick;
over the Jetson the Ethernet switch (Jetson, 3 Airy, 2 MCUs); the brake resistor bolted flat on
the bottom plate (the frame its heat sink); the push-and-hold power button and a 16 mm red E-stop
through the back plate. Over the boards, one power distribution board (2026-12-05, replaces the
rear power shelf: contactor, Class T, shunt, MIDI fuses, Pilz relay, panel buttons): the pack's
lead in, a MOSFET motor-bus switch with precharge, six fused outputs (arms, legs, waist, electronics),
bus current sense and the brake chopper. The E-stop opens the motor-bus switch and the drives' enable;
the electronics output stays live (the finger ratchets lock unpowered: the robot stays hung). The wiring: docs/superpowers/specs/2026-11-29-electrical-architecture.md.

Battery (2026-11-29, was 13S4P: its 54.6 V full is over the CubeMars drivers' 52 V): a backpack,
12S4P 21700 high-drain 5 Ah cells (>= 45 A each, P50B class; 20 Ah, 36.0-50.4 V, ~0.86 kWh,
~3.8 kg with case and BMS), 8 x 6 cells standing fore-aft, on the back plate's rails, out in one move.
Its smart BMS (>= 200 A continuous / 300 A 10 s) is the main switch: MOSFET discharge switch with
precharge, over-current and short-circuit trip, and a bolt-down 58 V main fuse, all inside the case.

Lidars (cad/tools/lidar_airy_study.py): three RoboSense Airy (hemispherical 360 x 90 deg):
two on the chest front, the upper one tilted 20 deg up (the rung under the hands), the
lower 30 deg down (the footholds), their optical centres >= 10 mm proud of the front face
(sunk flush, the hand rung's view grazes the chest: 62 % -> 31 %); one on the head pedestal at
the back of the top plate, 20 deg up toward the back (the rungs above, over the raised arms).

Head pedestal (7075, head_mount): a flange bolted to the top plate (4 x M5), a hollow neck lofted
up to the tilted lidar disc (4 x M3 into the Airy's base); the lidar's cable runs down inside
the neck into the chest. The neck stays in front of the lidar's base plane: the Airy sees
nothing behind that plane, so the pedestal hides nothing.

Guard cage (cage): one bent 6061 tube (16 x 1.5) per side, as v2's cage -- in front of the chest
a hoop whose post stands 12 mm ahead of the front lidars' foremost point, from under the
lower one's bottom to over the upper one's top, so a wall or a rung meets the tube first; it
runs back over the top plate (saddle clamps), jogs in to y = +-50 (v2: the raised upper arms
pass the head there) and arches over the head lidar, landing on the top plate in front of
the backpack (the pack lifts 20 mm clear of the back stop and comes away backward, under the arch).
"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cadgen import build123d as bd
from real.cnc import machined
from real.encos import body
from real.hip import C, R, hull, _xz, AL7075
from real.pelvis import ZW, BR

ZS, SY = 436.0, 89.0            # shoulder-flexion axis height, output faces at +-SY
PT = 6.0                        # side plate thickness (y 89..95); FEA hanging case: ample
XD = 95.0                       # chest half depth (front / back plate outer faces)
ZB0, ZB1 = ZW + 3.0, ZW + 11.0  # bottom plate (252 .. 260)
FLEX = "A13720"                 # shoulder-flexion drive (2026-12-01: was A10020-P2-24, 330 N.m short at ~105 kg)
ZT0 = ZS + 87.0                 # top plate underside (the A13720s, r 85, reach 521)
ZBOX = 400.0                    # the chest is a box up to here, then narrows to the shoulder rings
PACK = (86.0, 184.0, 141.0)     # backpack: 12S4P (8 x 6 x 21700 standing fore-aft) + case + BMS
PACK_M = 3.8
PACK_NAME = "battery 12S4P 20Ah (backpack)"
PACK_MOVING = {PACK_NAME}
# (2026-12-06) the anchor beam is also the carry handle: its axis (x, z) behind the back plate, low over the pack
# (the lifted pack's top 431, the beam's underside 451) and 40 mm off the back plate (x -95) for the fingers;
# round Ø30 between its ends, the Ø17 rope eye kept. Was (-118, 550): 8 mm off the back, under the head lidar.
ANCHOR = (-150.0, 470.0)
# (2026-12-05) compact power: the BMS in the pack switches, precharges and trips; one board in the chest
# distributes; a 16 mm E-stop (head 28 mm, 18 proud) beside the power button. Chest frame, mm.
PDB = "power distribution board"
ESTOP = "power E-stop 16 mm"
POWER_LAYOUT = {
    # 6 fused outputs (PCB bolt-down 58 V fuses: arms 125 A, legs 60 A, waist 20 A, electronics 10 A),
    # MOSFET motor-bus switch + precharge (the E-stop opens it), Hall bus-current sensor, brake chopper; on
    # standoffs over the boards
    PDB: ((-10.0, 17.5, 324.0), (120.0, 85.0, 25.0), 0.25),
    # over the anchor beam (its top 489), under the top plate (z 526)
    ESTOP: ((-XD - 9.0, 0.0, 508.0), (18.0, 28.0, 28.0), 0.02),                # the red head, outside
    "power E-stop contacts": ((-XD + 4 + 12.5, 0.0, 508.0), (25.0, 18.0, 18.0), 0.01),   # behind the plate
}
EXTERNAL_BAY = {PACK_NAME, ESTOP}
# Raise the pack and cradle above the opposite arm at maximum folded extension.
PACK_RISE = 10.0
PACK_LIFT = 20.0
PACK_Z0 = ZB0 + 8.0 + PACK_RISE
AIRY = (30.0, 63.0, 0.24)       # radius, height, kg
# lidar mounts: base centre (x, z), axis elevation (deg), azimuth 0 = forward / 180 = back
LIDARS = {"lidar front-up": ((107.0, 360.0), 20.0, 0.0),
          "lidar front-down": ((112.0, 285.0), -30.0, 0.0),
          "lidar back-up": ((-70.0, 600.0), 20.0, 180.0)}


HX = -60.0                      # head pedestal centre on the top plate (x); its flange x -95..-25
TUBE = (8.0, 1.5)               # guard tube radius, wall
# guard: one tube, left front foot -> left front hoop -> over the top plate -> head hoop -> right
# side, mirrored. Bends r 20. Posts at y +-88 (at +-95 the arm turned 12 deg inward met them): on what the lidars are for
# (lidar_airy_study targets) they cost the footholds 2 points and nothing else (start rung 62 %);
# at y +-75 the start rung lost 8. The head hoop stands at x -20, in front of the head lidar's
# base plane and behind the front ones': none of the three sees it.
GY = 88.0                       # the front hoops' plane: the arm (rotation actuator) turned 12 deg inward passes 5 mm outside
# (2026-12-01) the run over the top plate at z ZG (was 516: the top plate went up 23 mm for the A13720s and the tube
# stayed, through the flexion drives' tops -- found against the vendor STEPs); the tube now lies on the plate
ZG = ZS + 87.0 + 3.0 + 7.0 + TUBE[0]          # (2026-12-01) 2 mm over the plate: the clamps keep a floor under it
_HALF = [(103.0, GY, 300.0), (194.0, GY, 266.0), (194.0, GY, 436.0), (112.0, GY, ZG),
         (40.0, GY, ZG), (-20.0, 50.0, ZG), (-20.0, 50.0, 690.0)]
CAGE = _HALF + [(x, -y, z) for x, y, z in _HALF[::-1]]


def _axis(el, az):
    e, a = math.radians(el), math.radians(az)
    return (math.cos(e) * math.cos(a), 0.0, math.sin(e)) if az in (0.0, 180.0) else None


def shoulder_actuators():
    return {s: bd.Location(bd.Plane(origin=(0, sg * SY, ZS), x_dir=(1, 0, 0), z_dir=(0, sg, 0))) * body(FLEX)
            for s, sg in (("L", 1), ("R", -1))}


def lidars():
    """Airy bodies: base disc on the mount, the dome along the axis"""
    out = {}
    for n, ((x, z), el, az) in LIDARS.items():
        ax = _axis(el, az)
        out[n] = bd.Solid.make_cylinder(AIRY[0], AIRY[1], bd.Plane(origin=(x, 0, z), z_dir=ax))
    return out


def bay():
    """boards on the bottom plate and the backpack: name -> (centre, size, kg)"""
    z = ZB1
    return {"Jetson Orin NX + carrier": ((-30.0, -42.0, z + 20), (100.0, 80.0, 40.0), 0.35),
            "IMU MTi-630": ((0.0, 25.0, z + 12), (57.0, 42.0, 24.0), 0.06),
            # (2026-12-23) one stack on the solid middle of the floor (the three boxes stood over its open windows, the
            # brick with nothing to cool it): the DC-DC brick's base plate on the floor, 0.5 mm pad between, the 12 V
            # board on its pins (electrical/onboard/aux12), the two 40 x 32 MCU boards end to end 18 mm over that
            "DC-DC CQB100W-48S12-C": ((*BRICK, z + 0.5 + 6.35), (36.8, 57.9, 12.7), 0.066),
            "DC-DC 12 V board": ((58.0, 0.0, z + 13.2 + 7.0), (56.0, 80.0, 14.0), 0.04),
            "MCU R STM32H723 (right arm + leg, waist)": ((58.0, -20.0, z + 33.5), (32.0, 40.0, 8.0), 0.02),
            "MCU L STM32H723 (left arm + leg)": ((58.0, 20.0, z + 33.5), (32.0, 40.0, 8.0), 0.02),
            **POWER_LAYOUT,
            # (2026-12-02) two BotBlox GigaBlox (5-port gigabit boards, 45 x 45 x 16, 5.1-60 V) side by side and linked:
            # 8 ports free (Jetson, 3 Airy, 2 MCUs, 2 spare), on standoffs over the Jetson
            "Ethernet switch": ((-30.0, -65.0, z + 53.5), (90.0, 45.0, 16.0), 0.036),
            # 50 W aluminium-housed 2.2 ohm (HS50 class), bolted flat on the bottom plate: the frame is its
            # heat sink (a 300 J lowering heats it ~17 K; its pulse rating is 5 x for 5 s)
            "brake resistor": ((-2.0, 67.0, z + 8), (52.0, 30.0, 16.0), 0.05),
            # the Jetson's two Wi-Fi antennas (M.2 Key E card on the J401), flat, on its outboard side facing the
            # side plate's window (z 270..330): the chest is a frame, open there
            "Wi-Fi antenna 1": ((-60.0, -86.5, 285.0), (40.0, 1.5, 10.0), 0.005),
            "Wi-Fi antenna 2": ((0.0, -86.5, 285.0), (40.0, 1.5, 10.0), 0.005),
            # push-and-hold power button (16 mm, panel), through the back plate over the pack: a press wakes
            # the power board (precharge, then the contactor), a 2 s hold powers down
            "power button": ((-81.0, 0.0, 450.0), (20.0, 18.0, 18.0), 0.01),
            PACK_NAME: ((-XD - 4 - PACK[0] / 2, 0.0, PACK_Z0 + PACK[2] / 2), PACK, PACK_M)}


PACK_KEEPER = "power pack keeper"
BRICK = (49.9, 0.0)             # the DC-DC brick's centre on the chest floor, long axis along y
# M3 tapped through the floor: the brick's four screws (M3 x 20 from the 12 V board down through the brick), then two
# 13 mm standoffs under the board's front edge (aux12/make_aux12.py SCREWS, H7, H8: x = 30 + board x, y = 40 - board y)
BOARD_HOLES = [(BRICK[0] + sx * 13.1, sy * 23.6) for sx in (-1, 1) for sy in (-1, 1)] + [(82.3, 6.8), (82.3, -16.0)]


def _pack_mounts():
    """the pack's U-cradle, back stop and removable keeper bar"""
    mounts = {}
    def xhole(x,y,z,r,length):
        return bd.Pos(x,y,z) * bd.Rot(0,90,0) * bd.Cylinder(r,length)
    # Fixed U-cradle, lower back stop and a removable crossbar restrain the pack
    # along all three axes. The pack lifts past the stop after withdrawing the bar.
    # (2026-12-05) the stop against the pack's own back face (x -185): the doubler panel that carried the
    # Class T fuse between them is gone
    cradle = bd.Pos(-142,0,258) * bd.Box(94,193,4)
    cradle += bd.Pos(-187,0,266) * bd.Box(4,193,12)
    keeper = bd.Pos(-150,0,405.5) * bd.Box(18,185,8)
    for sign in (-1,1):
        y = sign*94.5
        cradle += bd.Pos(-150,y,334) * bd.Box(25,4,152)
        cradle += bd.Pos(-107,y,308) * bd.Box(24,4,96)
        cradle += bd.Pos(-97,sign*87.25,308) * bd.Box(4,18.5,96)
        for z in (300-PACK_RISE,350-PACK_RISE):
            cradle -= xhole(-97,sign*84,z,2.25,6)
        cradle -= bd.Pos(-150,y,405.5) * bd.Rot(90,0,0) * bd.Cylinder(2.25,6)
        keeper -= bd.Pos(-150,sign*87.5,405.5) * bd.Rot(90,0,0) * bd.Cylinder(1.65,10)
    mounts["power pack cradle"] = cradle
    mounts[PACK_KEEPER] = keeper
    for name in ("power pack cradle", PACK_KEEPER):
        mounts[name] = bd.Pos(0,0,PACK_RISE) * mounts[name]
    return mounts


def _ring_y(n, pcd, x, z, r, y0, y1):
    cut = None
    for i in range(n):
        a = 2 * math.pi * i / n
        c = bd.Pos(x + pcd / 2 * math.cos(a), (y0 + y1) / 2, z + pcd / 2 * math.sin(a)) * bd.Rot(90, 0, 0) * bd.Cylinder(r, abs(y1 - y0))
        cut = c if cut is None else cut + c
    return cut


def _wedge(name):
    """the mount block for one front lidar, a part of its own: from the front plate's outer face to the tilted
    base disc, hollow (4 mm walls), a 6 mm lip round its open base held by 4 x M3 driven from inside the chest
    through the front plate. Returns (block, the front plate's cuts)."""
    (x, z), el, _ = LIDARS[name]
    e = math.radians(el)
    tx, tz = -math.sin(e), math.cos(e)                    # in-plane direction of the base disc (x-z)
    # (2026-12-01 machinability) the face under the Airy's base runs to r 28 (its M3 on 44 keep 4 mm): at r 32 one
    # end came within 1 mm of the plate and the block ended in a knife edge. An end near the plate drops square to
    # the disc back to it; a far end runs to the plate 4 mm past
    ex, ez = math.cos(e), math.sin(e)
    p1, p2 = (x + 28 * tx, z + 28 * tz), (x - 28 * tx, z - 28 * tz)
    lo_p, hi_p = sorted((p1, p2), key=lambda q: q[1])
    def foot(p, sg):
        return (XD, p[1] - (p[0] - XD) * ez / ex) if p[0] - XD < 10 else (XD, p[1] + sg * 4)
    pts = [foot(lo_p, -1), lo_p, hi_p, foot(hi_p, 1)]
    sk = bd.Polygon(*pts, align=None)
    w = bd.extrude(bd.Plane(origin=(0, 33, 0), x_dir=(1, 0, 0), z_dir=(0, -1, 0)) * sk, amount=66)
    lo, hi = pts[0][1], pts[-1][1]
    off = bd.offset(sk, -4)                                 # 4 mm walls (a hull with the opening thinned them to 0.5)
    sec = [(off & R(xx - 0.01, xx + 0.01, lo - 50, hi + 50)).bounding_box() for xx in (XD + 4, XD + 5.5)]
    z0, z1 = max(lo + 10, max(q.min.Y for q in sec) + 1), min(hi - 10, min(q.max.Y for q in sec) - 1)   # the opening
    cav = off + R(XD - 1, XD + 5, z0, z1)
    cav = bd.extrude(bd.Plane(origin=(0, 29, 0), x_dir=(1, 0, 0), z_dir=(0, -1, 0)) * cav, amount=58)
    ax = bd.Vector(math.cos(e), 0, math.sin(e))
    o, u, v = bd.Vector(x, 0, z), bd.Vector(tx, 0, tz), bd.Vector(0, 1, 0)
    for i in range(4):                                    # the Airy's 4 x M3 on 44
        a = math.radians(90 * i + 45)
        cav += bd.Solid.make_cylinder(1.6, 12, bd.Plane(origin=o - 8 * ax + 22 * math.cos(a) * u + 22 * math.sin(a) * v, z_dir=ax))
    lip = (bd.Pos(XD + 2, 0, (lo + hi) / 2) * bd.Box(4, 66, hi - lo)) & w
    opening = bd.Pos(XD + 2, 0, (z0 + z1) / 2) * bd.Box(6, 46, z1 - z0)
    block = (w - cav) + (lip - opening)
    holes = [bd.Pos(XD + 1, sy, zh) * bd.Rot(0, 90, 0) * bd.Cylinder(1.25, 8) for sy in (-27.0, 27.0) for zh in (lo + 7, hi - 7)]
    for h in holes:
        block -= h                                        # tapped M3 in the lip
    cut = bd.Pos(XD - 2, 0, (z0 + z1) / 2) * bd.Box(6, 46, z1 - z0)
    for h in holes:
        cut += bd.Pos(XD - 2, h.location.position.Y, h.location.position.Z) * bd.Rot(0, 90, 0) * bd.Cylinder(1.7, 8)
    return block, cut


# ---- the chest as bolted parts (2026-11-30, the user's calls: no big block milled hollow, and no small pieces
# either -- few parts, face-to-face joints, M4/M5 into thick metal, dowelled where the load goes through)
#   side frames: milled (2.5D, one side) from 18 mm plate: a 6 mm web with thick rims -- a foot on the bottom
#       plate (y 83..95, 12 tall, 4 x M5 + 2 dowels), front and back rims (12 deep, 10 wide) that take the front /
#       back plates' M4, and a top-back corner squared up to the top plate (2 x M5); the web carries the drive
#   bottom plate: 6 mm, the waist drive's 5 mm boss milled on it, under the side frames' feet
#   front / back plates: 4 mm between the side frames, M4 into the rims; the battery rails milled on the back plate
#   top plate: 5 mm over the side frames, on the squared corners and the arcs' flats
#   waist ring (turned): the waist bearing's outer race in its bore, held down by a shoulder over it (r 71) and
#       up by the clamp ring under it (12 x M3): hanging, the pelvis and legs hang on the bearing, not on the
#       waist drive's output; 9 x M4 down through the bottom plate into the shoulder
#   two lidar blocks on the front plate (milled, a lip, 4 x M3)
YI = SY                                             # the front / back plates span y -89..89, between the webs
XI = XD - 4                                         # front / back plates' inner faces (x +-91)
ZT1 = ZT0 + 3                                       # top plate underside (z 503 .. 508)
RING = (71.0, 75.0, 83.0)                           # waist ring: shoulder inner r (RB12016's outer race face), seat r, outer r
RING_BOLTS = (0, 20, -20, 70, -70, 90, -90, 110, -110)   # deg, M4 on r 77: clear of the bottom windows and the harness slot
CLAMP = (4.0, 12, 79.0)                             # outer race clamp ring under the bearing: thickness, M3 count, their r
FOOT = (6.0, 12.0)                                  # the foot's inward width (y 83..89), height (z 260..272)
RIM = (10.0, 8.0)                                   # front / back / top rims: inward depth (y 79..89), width
ZBP = ZB1 - 6.0                                     # bottom plate 6 mm (z 254 .. 260), the waist boss under it
ZRB = 292.0                                         # the back rim starts over the power board
FRONT_M4 = (280.0, 320.0, 336.0, 390.0)             # z of the front plate's M4; 280 and 320 also hold the guard's feet
BACK_M4 = (300.0, 350.0, 400.0, 450.0, 480.0)
TOP_M5 = (-84.0, -50.0)                             # x of the top plate's M5 into each corner
FOOT_M5, FOOT_PIN = (-80.0, -30.0, 30.0, 80.0), (-55.0, 55.0)


def _rim(sk, sg, depth):
    """an in-plane (x, z) sketch extruded inward from the web's inner face (y = +-89)"""
    return _xz(sk, SY - depth, depth) if sg > 0 else _xz(sk, -SY, depth)


def side_frame(sg):
    y0 = SY if sg > 0 else -SY - PT
    prof = hull(C(0, ZS, 92), R(-XD, XD, ZB1, ZBOX), R(-XD, -20, ZT1 - 8, ZT1)) & R(-XD, XD, ZB1, ZT1)
    f = _xz(prof, y0, PT)
    f -= _xz(hull(C(-50, 303, 28), C(50, 303, 28)), y0 - 1, PT + 2)          # windows (air, cables, mass)
    for win in (R(14, 78, 310, 345) - C(0, ZS, 95), R(-78, -14, 310, 345) - C(0, ZS, 95)):
        f -= _xz(bd.fillet(win.vertices(), 6), y0 - 1, PT + 2)
    # (2026-12-01 machinability) the 2 mm round on the outer face's edges only: on the inner face the rims run on
    # flush, and a round there left a groove along every rim no tool reaches
    f = bd.fillet(f.edges().filter_by(lambda e: abs(e.center().Y - sg * (SY + PT)) < 0.1), 2)
    rims = _rim(R(-XI, XI, ZB1, ZB1 + FOOT[1]), sg, FOOT[0])                 # between the front and back plates
    rims += _rim(R(XI - RIM[1], XI, ZB1 + FOOT[1], ZBOX), sg, RIM[0])
    rims += _rim(R(-XI, -XI + RIM[1], ZRB, ZT1), sg, RIM[0])
    rims += _rim(R(-XI, -40, ZT1 - 12, ZT1), sg, RIM[0])
    f += rims - _xz(C(0, ZS, 88), -SY, 2 * SY)                               # clear of the drive (r 85)
    f -= bd.Pos(0, y0 + PT / 2, ZS) * bd.Rot(90, 0, 0) * bd.Cylinder(37, PT + 2)   # the bracket's boss (r 34) to the output
    # (2026-12-01, the vendor STEP) the A13720's front ring is 20 mm behind its output face (its nose r 62 / 47 / 35
    # in front of it): a 20 mm ring under the plate reaches it, windowed between the bolts; 12 x M4 x 40 through both
    ring = bd.Pos(0, sg * (SY - 10.0), ZS) * bd.Rot(90, 0, 0) * (bd.Cylinder(84.0, 20.0) - bd.Cylinder(72.0, 20.0))
    for i in range(12):
        ring -= bd.Pos(0, sg * (SY - 10.0), ZS) * bd.Rot(0, 30 * i + 15, 0) * bd.Pos(78.0, 0, 0) * bd.Box(14.0, 12.0, 11.0)   # between the bolts
    f += ring
    f -= _ring_y(12, 155.0, 0, ZS, 2.25, min(y0, sg * (SY - 20.0)) - 1, max(y0 + PT, sg * (SY - 20.0)) + 1)   # 12 x M4 on 155
    yr = sg * (SY - RIM[0] / 2)                                               # the rims' screw line (y +-84)
    for z in FRONT_M4:                                                        # tapped M4, 10 deep
        f -= bd.Pos(XI - 4, yr, z) * bd.Rot(0, 90, 0) * bd.Cylinder(1.65, 8)
    for z in BACK_M4:
        f -= bd.Pos(-XI + 4, yr, z) * bd.Rot(0, 90, 0) * bd.Cylinder(1.65, 8)
    for x in TOP_M5:                                                          # tapped M5, 10 deep
        f -= bd.Pos(x, sg * 86, ZT1 - 5) * bd.Cylinder(2.1, 10)
    for x in FOOT_M5:
        f -= bd.Pos(x, sg * SY, ZB1 + 5) * bd.Cylinder(2.1, 10)
    for x in FOOT_PIN:                                                        # dowels 4 mm
        f -= bd.Pos(x, sg * SY, ZB1 + 3) * bd.Cylinder(2.0, 6)
    # Integral rear lifting ear on each structural side plate. The shackle
    # shouldered screw retains the transverse beam against this frame ear.
    ax, az = ANCHOR
    eye = C(ax, az, 19)
    root = R(-93, -71, az - 30, az + 30)
    ear = _xz(hull(eye, root) - C(ax, az, 8.5), y0, PT)
    # Integral 5 mm outer rib carries lateral thrust down over the rear rim.
    # Two fitted dowels positively clock the beam independently of screw friction.
    rib = _xz(hull(eye, R(-93, -70, az - 45, az + 25)) - C(ax, az, 8.5),
              SY+PT if sg > 0 else -SY-PT-5, 5)
    f += ear + rib
    f -= bd.Pos(ax, sg*94.5, az + 13) * bd.Rot(90,0,0) * bd.Cylinder(2.5,13)
    return f


@machined
def _frame_parts():
    """{name: solid} of the bolted chest, chest frame"""
    P = {"side frame L": side_frame(1), "side frame R": side_frame(-1)}
    zc = (ZBP + ZB1) / 2
    bottom = bd.Pos(0, 0, zc) * bd.Box(2 * XD, 2 * (SY + PT), ZB1 - ZBP)
    bottom = bd.fillet(bottom.edges().filter_by(bd.Axis.Z), 6)
    bottom += bd.Pos(0, 0, (ZW + ZBP) / 2) * (bd.Cylinder(36, ZBP - ZW) - bd.Cylinder(27.1, ZBP - ZW))   # on the drive
    for i in range(6):                                                      # waist output 6 x M4 on 50
        a = math.radians(60 * i)
        bottom -= bd.Pos(25 * math.cos(a), 25 * math.sin(a), (ZW + ZB1) / 2) * bd.Cylinder(2.25, ZB1 - ZW + 2)
    harness = bd.Pos(-60, 0, ZB0) * bd.Box(24, 60, 40)                     # the harness passes up through bottom and ring
    wins = None
    for sx in (-60.0, 60.0):                                                # four windows outside the waist (FEA: 35 MPa)
        for sy in (-58.0, 58.0):
            w = bd.Pos(sx, sy, ZB0) * bd.Box(40, 40, 40)
            wins = w if wins is None else wins + w
    bottom -= harness + wins
    for d in RING_BOLTS:
        a = math.radians(d)
        bottom -= bd.Pos(77 * math.cos(a), 77 * math.sin(a), zc) * bd.Cylinder(2.25, 12)
    for sg in (1, -1):
        for x in FOOT_M5:
            bottom -= bd.Pos(x, sg * SY, zc) * bd.Cylinder(2.75, 12)
        for x in FOOT_PIN:
            bottom -= bd.Pos(x, sg * SY, zc) * bd.Cylinder(2.0, 12)
    for x, y in BOARD_HOLES:                         # M3 (2.5 tap drill)
        bottom -= bd.Pos(x, y, ZBP + 3) * bd.Cylinder(1.25, 8)
    P["bottom plate"] = bottom
    top = bd.Pos((-XD + 70) / 2, 0, ZT1 + 2.5) * bd.Box(70 + XD, 2 * (SY + PT), 5)
    for sg in (1, -1):
        for x in TOP_M5:
            top -= bd.Pos(x, sg * 86, ZT1 + 2.5) * bd.Cylinder(2.75, 8)
    top -= bd.Pos(HX, 0, ZT1) * bd.Cylinder(12, 20)                         # the head lidar's cable
    for sx in (-28.0, 28.0):                                                # the head pedestal's 4 x M5
        for sy in (-24.0, 24.0):
            top -= bd.Pos(HX + sx, sy, ZT1) * bd.Cylinder(2.75, 20)
    for sg in (1, -1):                                                      # the guard's saddles and head-hoop feet, tapped M4
        for x, y in SADDLE_BOLTS + HEAD_FOOT_BOLTS:
            top -= bd.Pos(x, sg * y, ZT1 + 2.5) * bd.Cylinder(1.65, 8)
    P["top plate"] = top - bd.Pos(31, 0, ZT1) * bd.Box(68, 130, 20)         # x -3 .. 65 (was -25: the head-hoop feet sat over it)
    front = bd.Pos(XD - 2, 0, (ZB1 + ZBOX) / 2) * bd.Box(4, 2 * YI, ZBOX - ZB1)
    back = bd.Pos(-XD + 2, 0, (ZB1 + ZT1) / 2) * bd.Box(4, 2 * YI, ZT1 - ZB1)
    for sy in (70.0, -70.0):                                                # the battery rails, milled on
        back += bd.Pos(-XD - 2, sy, (PACK_Z0 + ZT0) / 2) * bd.Box(4, 10, ZT0 - PACK_Z0)
    for sy in (SY - RIM[0] / 2, -SY + RIM[0] / 2):
        for z in FRONT_M4:
            front -= bd.Pos(XD - 2, sy, z) * bd.Rot(0, 90, 0) * bd.Cylinder(2.25, 8)
        for z in BACK_M4:
            back -= bd.Pos(-XD + 2, sy, z) * bd.Rot(0, 90, 0) * bd.Cylinder(2.25, 8)
    back -= bd.Pos(-XD + 2, 0, PACK_Z0 + 40) * bd.Box(4.2, 60, 30)          # the pack's connector window
    back -= bd.Pos(-XD + 2, 0, 450.0) * bd.Rot(0, 90, 0) * bd.Cylinder(8.1, 10)   # the power button
    for sy in (-40.0, 40.0):                                                # lightening, the rails kept backed
        back -= bd.Pos(-XD + 2, sy, 385) * bd.Box(4.2, 48, 170)
    front -= bd.Pos(XD - 3, 0, 320) * bd.Box(10, 120, 18)                   # vents
    for sy in (-56.0, 56.0):
        front -= bd.Pos(XD - 2, sy, 330) * bd.Box(10, 32, 124)
    for n in ("lidar front-up", "lidar front-down"):
        blk, cut = _wedge(n)
        P[n.replace("lidar", "lidar block")] = blk
        front -= cut
    back -= bd.Pos(-XD + 2, 0, POWER_LAYOUT[ESTOP][0][2]) * bd.Rot(0, 90, 0) * bd.Cylinder(8.1, 10)   # the E-stop
    P["front plate"], P["back plate"] = front, back
    ring = bd.Pos(0, 0, (BR[2] + ZBP) / 2) * (bd.Cylinder(RING[2], ZBP - BR[2]) - bd.Cylinder(RING[1], ZBP - BR[2]))
    ring += bd.Pos(0, 0, (BR[3] + ZBP) / 2) * (bd.Cylinder(RING[1] + 0.5, ZBP - BR[3]) - bd.Cylinder(RING[0], ZBP - BR[3]))
    for d in RING_BOLTS:
        a = math.radians(d)
        ring -= bd.Pos(77 * math.cos(a), 77 * math.sin(a), ZBP - 4) * bd.Cylinder(1.65, 8)   # tapped M4
    t, n, rc = CLAMP
    clamp = bd.Pos(0, 0, BR[2] - t / 2) * (bd.Cylinder(RING[2], t) - bd.Cylinder(RING[0], t))
    for i in range(n):
        a = 2 * math.pi * (i + 0.5) / n
        clamp -= bd.Pos(rc * math.cos(a), rc * math.sin(a), BR[2] - t / 2) * bd.Cylinder(1.7, t + 2)
        ring -= bd.Pos(rc * math.cos(a), rc * math.sin(a), BR[2] + 4) * bd.Cylinder(1.25, 8)  # tapped M3
    P["waist ring"], P["waist clamp ring"] = ring, clamp
    P.update(_pack_mounts())
    # Single central pick-up hole through the beam along x. The beam seats
    # against both frame ears, with a shouldered fastener through each ear.
    # (2026-12-06) the carry handle: 22 mm square ends seat on the ears (screw + dowel), round Ø30 between them
    # (134 mm, a gloved hand's width)
    ax, az = ANCHOR
    beam = bd.Pos(ax, 0, az) * bd.Rot(90, 0, 0) * bd.Cylinder(15, 2*SY - 40)
    for sg in (-1, 1):
        end = bd.Pos(ax, sg*(SY - 11), az) * bd.Box(30, 22, 38)
        beam += bd.fillet(end.edges().filter_by(bd.Axis.Y), 4)
    eye_axis = bd.Pos(ax, 0, az) * bd.Rot(0, 90, 0)
    beam -= eye_axis * bd.Cylinder(8.5, 32)
    for sg in (-1, 1):
        beam -= bd.Pos(ax, sg*(SY-11), az) * bd.Rot(90, 0, 0) * bd.Cylinder(7, 22)
        beam -= bd.Pos(ax, sg*(SY-4.5), az + 13) * bd.Rot(90,0,0) * bd.Cylinder(2.5,9)
    P["anchor crossbeam"] = beam
    for sg, side in ((1, "L"), (-1, "R")):
        def along_y(y, radius, length):
            return bd.Pos(ax, sg*y, az) * bd.Rot(90, 0, 0) * bd.Cylinder(radius, length)
        # Custom shouldered M16x2 fastener. The flanged head bears directly on
        # the ear and overlaps the dowel end. Socket 10 AF x 5 deep.
        P["anchor retainer " + side] = (along_y(79, 6.9, 20) + along_y(94.5, 8, 11)
                                        + along_y(104, 12, 8))
        socket = bd.extrude(bd.RegularPolygon(10/math.sqrt(3),6), amount=6)
        P["anchor retainer " + side] -= bd.Pos(ax, sg*103, az) * bd.Rot(-sg*90,0,0) * socket
        # ISO 8734 5 x 18 dowel, flush outer end, 7 mm engagement in the beam.
        P["anchor dowel " + side] = bd.Pos(ax, sg*91, az + 13) * bd.Rot(90,0,0) * bd.Cylinder(2.5,18)
    return P


def chest_parts():
    return _frame_parts()


def chest():
    """the bolted chest as one shape (masses, clearances); its parts: chest_parts()"""
    return bd.Compound(list(chest_parts().values()))


@machined
def head_mount():
    (hx, hz), el, az = LIDARS["lidar back-up"]
    ax = bd.Vector(*_axis(el, az))
    o = bd.Vector(hx, 0, hz) - 8 * ax                                  # the disc's back face
    top = ZT0 + 8
    flange = bd.Pos(HX, 0, top) * bd.extrude(bd.RectangleRounded(70, 64, 10), amount=6)
    pl = bd.Plane(origin=o, x_dir=(0, 1, 0), z_dir=ax)
    neck = bd.loft([bd.Plane.XY.offset(top + 5) * bd.Pos(HX, 0) * bd.RectangleRounded(54, 50, 12), pl * bd.Circle(30)])
    # hollow: the cable channel from the lidar's base down into the chest
    # (2026-11-30 mass round) walls 4 mm (were 7: one 0.24 kg lidar on it)
    # (2026-12-03) the 12-01 offset() "shell" came out solid (no channel at all; an inner loft, tried, came within
    # 0.06 mm of the outer one): the channel is two bores, 14 up from under the flange, 18 along the lidar's axis from
    # its base, meeting inside the neck. The neck's loft met the disc's back face almost tangent near r 30
    # (a 3 deg feather): the disc runs 2 mm further back over the neck's end.
    disc = bd.Solid.make_cylinder(33, 10, bd.Plane(origin=o - 2 * ax, z_dir=ax))
    part = flange + neck + disc
    zc = o.Z + (HX - o.X) * ax.Z / ax.X                                 # the lidar's axis over the flange's centre
    part -= bd.Pos(HX, 0, (top - 1 + zc) / 2) * bd.Cylinder(7, zc - top + 1)   # 14 (two equal bores meet tangent)
    part -= bd.Solid.make_cylinder(9, (o - bd.Vector(HX, 0, zc)).length + 10.5, bd.Plane(origin=bd.Vector(HX, 0, zc), z_dir=ax))
    for sx in (-28.0, 28.0):
        for sy in (-24.0, 24.0):
            part -= bd.Pos(HX + sx, sy, top + 3) * bd.Cylinder(2.75, 8)
    for i in range(4):                                                 # 4 x M3 on 44 into the Airy's base
        a = math.radians(90 * i + 45)
        part -= bd.Solid.make_cylinder(1.6, 12, bd.Plane(origin=o - 2 * ax + pl.x_dir * 22 * math.cos(a) + pl.y_dir * 22 * math.sin(a), z_dir=ax))
    return part


def _tube(pts, r, wall=None, bend=20.0):
    """a bent tube along pts (wall None: the solid rod, to cut clamps with)"""
    path = bd.FilletPolyline(*pts, radius=bend)
    d = bd.Vector(*pts[1]) - bd.Vector(*pts[0])
    sec = bd.Circle(r) if wall is None else bd.Circle(r) - bd.Circle(r - wall)
    return bd.sweep(bd.Plane(origin=pts[0], z_dir=d) * sec, path=path, transition=bd.Transition.ROUND)


# (2026-11-30 audit) the guard's clamps were plain blocks with no bolt holes; the top saddle stood 4 mm on the top
# plate's front edge, the head hoop's foot mostly over the plate's cut-out. Now each is a clamp: a sleeve / socket
# round the tube, a flange with its bolts, an M4 set screw on the tube. Bolts: the front foot shares the front
# plate's M4 into the side frame's rim (z 280, 320); the saddle 2 x M4 and the head foot 3 x M4 tapped in the top plate.
SADDLE_X = 52.0                                                    # on the tube's straight run x 52 .. 92, on the plate
SADDLE_BOLTS = ((44.0, 74.0), (60.0, 74.0))                        # (x, |y|)
HEAD_FOOT_BOLTS = ((-31.0, 39.0), (-9.0, 39.0), (-31.0, 61.0))     # (x, |y|): the tube leaves toward +x +y


def _guard_clamps(sg):
    zt = ZT1 + 5                                                   # top plate's top face (508)
    rod = _tube(CAGE, TUBE[0])
    # front foot: a socket over the tube's end (along the tube), a pad on the front plate
    p0, p1 = bd.Vector(*CAGE[0]), bd.Vector(*CAGE[1])
    d = (p1 - p0).normalized()
    p0, d = bd.Vector(p0.X, sg * p0.Y, p0.Z), bd.Vector(d.X, sg * d.Y, d.Z)
    sock = bd.Solid.make_cylinder(11, 17, bd.Plane(origin=p0 - d * 3, z_dir=d))
    pad = bd.Pos(XD + 4, sg * 86.5, 300) * bd.Box(8, 17, 52)
    foot = bd.fillet(pad.edges().filter_by(bd.Axis.X), 3) + sock
    for z in (280.0, 320.0):
        foot -= bd.Pos(XD + 4, sg * (SY - RIM[0] / 2), z) * bd.Rot(0, 90, 0) * bd.Cylinder(2.25, 10)
        foot -= bd.Pos(XD + 6.5, sg * (SY - RIM[0] / 2), z) * bd.Rot(0, 90, 0) * bd.Cylinder(3.75, 3.01)
    # saddle: a sleeve along x round the tube on the top plate, a tab inboard with 2 bolts
    prof = bd.Plane(origin=(SADDLE_X - 9, 0, 0), x_dir=(0, 1, 0), z_dir=(1, 0, 0))
    sk = bd.Pos(sg * GY, ZG) * bd.Circle(11) + bd.Pos(sg * (GY - 7), zt + 2) * bd.Rectangle(22, 4)
    sad = bd.extrude(prof * sk, amount=18) & bd.Pos(SADDLE_X, sg * GY, zt + 20) * bd.Box(30, 40, 40)   # none under the plate's top
    sad += bd.Pos(SADDLE_X, sg * 75, zt + 2.5) * bd.Box(32, 14, 5)
    sad = bd.fillet(sad.edges().filter_by(bd.Axis.Z), 2)
    for x, y in SADDLE_BOLTS:
        sad -= bd.Pos(x, sg * y, zt + 2.5) * bd.Cylinder(2.25, 7)
    sad -= bd.Pos(SADDLE_X, sg * GY, ZG + 11) * bd.Cylinder(1.65, 8)            # M4 set screw on the tube
    # head hoop's foot: a sleeve up the vertical tube, a square flange on the top plate with 3 bolts
    hf = bd.Pos(-20, sg * 50, (zt + ZG + 30) / 2) * bd.Cylinder(12, ZG + 30 - zt)   # past the tube's bend (it left 0.05 mm at 548)
    fl = bd.Pos(-20, sg * 50, zt + 2.5) * bd.Box(32, 32, 5)
    hf = hf + bd.fillet(fl.edges().filter_by(bd.Axis.Z), 4)
    for x, y in HEAD_FOOT_BOLTS:
        hf -= bd.Pos(x, sg * y, zt + 2.5) * bd.Cylinder(2.25, 7)
    hf -= bd.Pos(-26, sg * 50, ZG + 24) * bd.Rot(0, 90, 0) * bd.Cylinder(1.65, 14)   # M4 set screw, on the straight tube
    # the tube's bend leaves the sleeve sideways: a slot there (the bend grazed the sleeve's wall to 0.04 mm)
    dx, dy = 60.0 / math.hypot(60.0, GY - 50.0), (GY - 50.0) / math.hypot(60.0, GY - 50.0)
    hf -= bd.Location(bd.Plane(origin=(-20, sg * 50, (zt + 5 + ZG + 20) / 2), x_dir=(dx, sg * dy, 0), z_dir=(0, 0, 1))) * \
        bd.Pos(15, 0, 0) * bd.Box(30, 26, ZG + 15 - zt)                         # the sleeve's half on that side
    return [foot - rod, sad - rod, hf - rod]


@machined
def cage():
    """the guard tube (6061) and its six clamps (7075), as {name: solid}"""
    cl = _guard_clamps(1) + _guard_clamps(-1)
    return {"guard tube": _tube(CAGE, *TUBE), "guard clamps": bd.Compound(cl)}


def assembly(waist=0.0):
    """chest frame, shoulder actuators, bay, backpack and lidars, coloured, turned by the waist angle"""
    AL, ACT = bd.Color(0.78, 0.80, 0.83), bd.Color(0.36, 0.37, 0.40)
    COL = {"battery": bd.Color(0.20, 0.45, 0.75), "Jetson": bd.Color(0.15, 0.50, 0.30), "IMU": bd.Color(0.90, 0.55, 0.15),
           "MCU": bd.Color(0.15, 0.50, 0.30), "DC-DC": bd.Color(0.15, 0.50, 0.30),
           "power button": bd.Color(0.85, 0.10, 0.10), "power": bd.Color(0.70, 0.20, 0.15),
           "Ethernet": bd.Color(0.15, 0.50, 0.30), "Wi-Fi": bd.Color(0.10, 0.10, 0.12), "brake": bd.Color(0.60, 0.60, 0.62)}
    out = []
    for n, p in chest_parts().items():
        p.color = bd.Color(0.55, 0.56, 0.60) if n.startswith("side") else bd.Color(0.70, 0.62, 0.45) if n.startswith("waist") else AL
        p.label = n; out.append(p)
    for a in shoulder_actuators().values():
        a.color = ACT; out.append(a)
    for n, (c, sz, _) in bay().items():
        b = bd.Pos(*c) * bd.Box(*sz)
        b.color = next(v for k, v in COL.items() if n.startswith(k)); b.label = n
        out.append(b)
    for n, l in lidars().items():
        l.color = bd.Color(0.12, 0.12, 0.14); l.label = n
        out.append(l)
    hm = head_mount(); hm.color = AL; hm.label = "head pedestal"; out.append(hm)
    for n, c in cage().items():
        c.color = bd.Color(0.20, 0.20, 0.22) if "tube" in n else bd.Color(0.55, 0.56, 0.58); c.label = n
        out.append(c)
    r = bd.Rot(0, 0, waist)
    res = []
    for o in out:
        q = r * o; q.color = o.color; res.append(q)
    return res


if __name__ == "__main__":
    from real import pelvis as P
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "STEP", "real")
    ch = chest()
    print("chest: valid %s, solids %d, %.0f g" % (ch.is_valid, len(ch.solids()), ch.volume * AL7075))
    things = {**{"shoulder " + k: v for k, v in shoulder_actuators().items()},
              **{n: bd.Pos(*c) * bd.Box(*s) for n, (c, s, _) in bay().items()}, **lidars(),
              "waist act": P.waist_actuator(), "waist bearing": P.waist_bearing()}
    for n, a in things.items():
        v = getattr(ch & a, "volume", 0.0)
        if v > 0.5:
            print("  OVERLAP chest / %s %.0f mm3" % (n, v))
    names = list(things)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            v = getattr(things[a] & things[b], "volume", 0.0)
            if v > 0.5:
                print("  OVERLAP %s / %s %.0f mm3" % (a, b, v))
    # the waist turning +-45 with everything on the chest, against the pelvis and both legs at zero pose
    from real.pelvis import leg_parts, place
    legs = [place(b, 0, 0, 0) * p for b, ps in leg_parts().items() for p in ps.values()]
    legs += [bd.mirror(q, bd.Plane.XZ) for q in legs]
    fixed = [P.pelvis()] + legs
    moving = [ch, head_mount()] + list(cage().values()) + list(lidars().values()) + [bd.Pos(*bay()[PACK_NAME][0]) * bd.Box(*PACK)]
    hits = []
    for yw in (-45, -20, 0, 20, 45):
        for mv in moving:
            c = bd.Rot(0, 0, yw) * mv
            for f in fixed:
                v = getattr(c & f, "volume", 0.0)
                if v > 0.5:
                    hits.append((yw, round(v)))
    print("waist sweep:", hits or "clear")
    m_frame = ch.volume * AL7075 / 1000
    m_bay = sum(m for _, _, m in bay().values())
    m_head = head_mount().volume * AL7075 / 1000
    m_cage = sum(v.volume for v in cage().values()) * 2.70e-3 / 1000
    print("torso: frame %.2f + head pedestal %.2f + guard %.2f + bay/pack %.2f + 3 Airy %.2f = %.2f kg (+ 2 shoulder actuators 4.36 kg)"
          % (m_frame, m_head, m_cage, m_bay, 3 * AIRY[2], m_frame + m_head + m_cage + m_bay + 3 * AIRY[2]))
    ch.label, ch.color = "chest", bd.Color(0.78, 0.80, 0.83)
    bd.export_step(ch, os.path.join(out, "chest.step"))
