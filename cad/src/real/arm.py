"""Arms of the real robot (left drawn; the right is its mirror about y = 0).

(2026-12-01, the 0.85 redraw: flexion A13720, abduction X15 on its barrel's front face, forearm line FY 18 mm
inboard under the outboard elbow X15 (layout C, locked 2026-12-01), AK80-64 roll, deviation drive in front of the wrist, finger 68 mm under W; the numbered notes below
describe the 2026-11-26 arm where they differ -- the constants' comments and the spec, section 1.1, hold today's.)

Chest frame (mm, torso.py): x forward, y left, z up; the shoulder-flexion axis is y at
(x 0, z 436), its A10020 output face at y = SY (89), inside the chest side plate's 66 mm
bore (plate y 89..95).

v2's chain (spec.py _arm): flexion (y) -> abduction (x) -> rotation (z) -> elbow (y) ->
forearm roll (z) -> wrist gimbal -> finger + hook. The abduction axis crosses the flexion
axis at (0, ABD_Y, 436); its A13720 points forward from its output face at x = XO (with the
arm raised to hang it points away from the wall), the upper arm on that face behind it.

1. shoulder bracket (7075): a boss through the chest bore onto the flexion output
   (6 x M5 on 50), a hub cup between the chest and the abduction barrel (its 12 mm floor
   on the output, its 6 mm wall out to y 139: the abduction axis at y 225, 30 mm wider than
   the barrel alone needs, so the arm turns 12 deg inward past the chest and the guard,
   v2's range; the M5 heads sit on the floor inside the cup, fitted before the abduction
   actuator), and the front
   flange that carries the abduction A13720 by its front ring (12 x M4 on 155); the
   upper arm's hub passes through the flange's bore onto the abduction output.
2. upper arm (7075): a hub through the bracket's bore onto the abduction output (3 x M5 on
   40), a back plate 2 mm behind the bracket's flange, two side gussets and a cap on the
   rotation A13720's rear face (20 x M4 on 155); the rotation actuator stands under the
   abduction axis, its output facing down at ROT_Z (186 mm under the abduction axis; v2's 200,
   ARM_OFF rot), its 29 mm hollow centre and the cap's centre hole for the arm's harness.
3. humerus (7075): under the rotation output (3 x M5 on 40), an L (the user's call): a top plate
   and an outboard plate on the elbow actuator's rear face, a gusset behind. The elbow is driven
   DIRECTLY by a MyActuator RMD-X15-P20-450 (user's call 2026-11-26, was an ENCOS A13720: 450 N.m
   peak / 145 rated, 3.5 kg, a 72 V motor run at 48 V: ~8.3 rad/s no-load against the 5.2 the
   climbs need). Belts and crank-rod-levers fail at this torque (spec 3.2). Elbow axis 97 mm
   under the rotation output; its body outboard, the output facing in at the arm's line y = ABD_Y.
4. forearm (7075): a C-cradle round the forearm-roll A10020-P1-12, which mounts only by the
   front ring at its output (10 x M4 on 116.5): the hub on the elbow output (6 of its 12 x M5
   on 100), a back plate over the roll actuator, two side arms either side
   of its body (x +-64..72) and a ring flange under it with the bore the wrist's hub passes
   through. The roll output faces down 154 mm under the elbow axis (v2 130: the elbow's
   X15's radius 83 + 3 air + the 6 mm deck + 2 + the 60 mm body).
5. wrist (gimbal: flexion y and deviation x crossing at the wrist centre W, 85 mm under the
   roll output). Two CubeMars AKE90-8, each held by its 82 mm front ring (8 x M4 on 73.5),
   its output (6 x M5 on 40) reached through a 56 mm bore, as at the shoulder and elbow.
   The deviation actuator's body sits CENTRED on W, in the room under the forearm, its
   output facing forward at x 27 (the user's call, 2026-11-26: v2's forward-pointing one
   stuck out 112 mm); the flexion one stands outboard of it (output y 302):
   - wrist link (7075) on the roll output: a top plate under the forearm's ring and a plate
     down the outboard side on the flexion actuator's ring;
   - gimbal (7075) on the flexion output: an L, its side plate between the deviation body and
     the wrist link, its flange on the deviation ring, the hand's hub through its bore.
6. hand (7075): on the deviation output (6 x M5 on 40) through the gimbal's bore, a plate down
   to the finger AK60-39 (axis y, 97 mm under W: v2's 93.5 + 3.5 to clear the deviation body), held by its 78 mm housing ring
   (8 x M3 on 68). The finger's body points INBOARD (v2: outboard; here, 64 mm off W, the
   flexion actuator is nearer than v2's 92 and an outboard finger met it at +20 deviation).
   The hook (7075) on the finger output: v2's size (back 110, lip 40, 12 thick, 65 wide),
   bolted on turned over, its lip toward -x with the arm down (toward the wall when hanging).
"""
import math, os, sys
from functools import cache
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cadgen import build123d as bd
from real.cnc import machined
from real.encos import body
from real.hip import C, R, hull, _xz, _yz, loc, AL7075
from real.torso import ZS, SY, PT

HUB_Y0, HUB_F, HUB_Y1 = SY + PT + 2.0, 109.0, 139.0   # hub cup: floor y 97..109 (2 mm off the chest side plate), rim 139
XO, FT = 0.0, 8.0                         # abduction output face (x); front flange x -8..0
ABD_Y = HUB_Y1 + 1.0 + 85.0               # abduction axis: 1 mm air between the hub and the A13720 barrel
HUB_R = 48.0
FL_R = 89.5                               # strengthened ring, with clearance to the rotating cap


def _ycyl(r, y0, y1, x=0.0, z=ZS):
    return bd.Pos(x, (y0 + y1) / 2, z) * bd.Rot(90, 0, 0) * bd.Cylinder(r, y1 - y0)


def _xcyl(r, x0, x1, y=ABD_Y, z=ZS):
    return bd.Pos((x0 + x1) / 2, y, z) * bd.Rot(0, 90, 0) * bd.Cylinder(r, x1 - x0)


def abduction_actuator():
    """(2026-12-01) a MyActuator RMD-X15-P20-450, as the elbow's: the A13720's 400 N.m was short at ~105 kg"""
    return loc((XO, ABD_Y, ZS), (-1, 0, 0)) * x15()


@machined
def shoulder_bracket():
    # (2026-12-01) on the A13720 flexion output (pilot 70, 3 x M5 on 40); was the A10020's
    boss = _ycyl(34.0, SY, SY + 2.5) + _ycyl(34.0, SY + 2.0, HUB_Y0 + 1.0)   # on the output only (r < 35), 3 mm off the plate's bore
    hub = bd.fillet(_xz(C(0, ZS, HUB_R), HUB_Y0, HUB_Y1 - HUB_Y0).edges(), 2.0)
    hub -= _xz(C(0, ZS, HUB_R - 10), HUB_F, HUB_Y1 - HUB_F + 1)
    # the flange runs across the cup as a diaphragm (from its floor), clear of the M5 heads beside it
    # (2026-12-01) the X15 mounts by its barrel's front face (16 x M5 on 154) 13 mm behind its output face: the flange
    # is a ring there (x 5 .. 13) round the drive's 144 housing step, the upper arm's hub in front of the output face
    # (2026-12-01 FEA: 8 thick, 516 MPa) the ring 19 thick, x -6 .. 13: forward of the output plane it stays outside the
    # X15's housing (r 72) and the upper arm's hub (r 57), 4 mm off the upper arm's back plate (x .. -10)
    fl = bd.fillet(_yz(hull(C(ABD_Y, ZS, FL_R), R(HUB_F - 3, HUB_Y1, ZS - HUB_R, ZS + HUB_R)), XO + 13.0, 19.0).edges(), 2.0)
    part = boss + hub + fl
    part -= _xcyl(72.5, XO - 7.0, XO + 14.0)                              # round the drive's housing step (r 72)
    # 16 x M5 on 154 into the barrel's front face, low heads on the flange's front face (in the 5 mm to the output plane)
    for i in range(16):
        a = math.radians(22.5 * i + 11.25)
        y, z = ABD_Y + 77.0 * math.cos(a), ZS + 77.0 * math.sin(a)
        part -= _xcyl(2.75, XO - 7.0, XO + 14.0, y, z) + _xcyl(4.75, XO - 7.0, XO + 5.0, y, z)   # heads sunk 8 mm deep
        # (2026-12-01 machinability) each head pocket opened into the bore (it met it at 0.25 mm: a knife edge)
        part -= _yz(hull(C(y, z, 4.75), C(ABD_Y + 70.0 * math.cos(a), ZS + 70.0 * math.sin(a), 4.75)), XO + 5.0, 12.0)
    # (2026-11-26 trim) the cup's wall front and back, away from the flange: two windows 22 x 60 (r 6),
    # 4 mm off the floor and the rim (FEA: 6-12 MPa there)
    win = bd.Pos((HUB_F + HUB_Y1) / 2, ZS) * bd.RectangleRounded(HUB_Y1 - HUB_F - 8, 60, 6)
    part -= _yz(win, 55.0, 35.0) + _yz(win, -20.0, 35.0)
    # the A13720 flexion output (vendor STEP 2026-12-01): 3 x M5 on 40 + 3 x M5 on 50, heads on the floor, and
    # 3 x 6 dowels on 54.4 (7.2 deep in the output) -- 3 x M5 alone hold ~60 N.m by friction, the drive gives 400
    for (n, pcd, r, a0) in ((3, 40.0, 2.75, 90), (3, 50.0, 2.75, 150), (3, 54.4, 3.0, 90)):
        for i in range(n):
            a = math.radians(120 * i + a0)
            x, z = pcd / 2 * math.cos(a), ZS + pcd / 2 * math.sin(a)
            part -= _ycyl(r, SY - 1, HUB_F + 1 if r < 3 else SY + 8, x, z)
    return part


ROT_Z = ZS - 186.0                        # rotation output face (down); the actuator's rear face at ROT_Z + 84.5
                                          # (was 200, v2's: the cap had 20 mm under the abduction barrel; now 6, over
                                          # the M4 heads -- the user's call 2026-11-27, the arm 25 % longer than a person's)
CAP0, CAP_T = ROT_Z + 84.5, 10.0          # cap on the rear face: z 320.5 .. 330.5 (the abduction barrel 20 mm over it)
BP0, BP_T = XO - FT - 2.0, 12.0           # back plate x -22 .. -10, 2 mm behind the bracket's flange
G0, G_T = 56.0, 8.0                       # side gussets at y = ABD_Y +- 56..64


def rotation_actuator():
    return loc((0.0, ABD_Y, ROT_Z), (0, 0, -1)) * body("A13720")


@machined
def upper_arm():
    hub = _xcyl(57.0, BP0 - 1, XO)                                        # on the X15 output (12 x M5 on 100), inside the bracket's 120 bore
    # round the abduction output r 40 (was 50; FEA 2026-11-26: the rim over the axis saw < 10 MPa): 15 mm
    # of plate outside the 3 x M5 counterbores; r 20 top corners so the plate clears the bracket's hub at
    # abduction -12 now the cap sits 14 mm higher (the shortened arm, 2026-11-27)
    back = _yz(hull(C(ABD_Y, ZS, 64), C(ABD_Y - 60, CAP0 + 20, 20), C(ABD_Y + 60, CAP0 + 20, 20),
                    R(ABD_Y - 80, ABD_Y + 80, CAP0, CAP0 + 10)), BP0, BP_T)
    cap = bd.Pos(0, ABD_Y, CAP0 + CAP_T / 2) * bd.Cylinder(85, CAP_T)
    # gussets: back plate -> cap, kept outside r 88 round the abduction axis where they pass under its barrel
    gus = bd.Polygon((BP0 - BP_T + 3, CAP0 + 3), (40, CAP0 + 3), (40, CAP0 + CAP_T + 4), (BP0, ZS - 86),
                     (BP0 - BP_T + 3, ZS - 36), align=None)
    gs = [_xz(gus, ABD_Y + G0 if sg > 0 else ABD_Y - G0 - G_T, G_T) for sg in (1, -1)]
    back, cap = bd.fillet(back.edges(), 2.0), bd.fillet(cap.edges(), 1.5)
    gs = [bd.fillet(g.edges(), 1.5) for g in gs]
    part = hub + back + cap + gs[0] + gs[1]
    # cap: harness hole over the actuator's hollow centre, four windows between the gussets
    part -= bd.Pos(0, ABD_Y, CAP0 + CAP_T / 2) * bd.Cylinder(16, CAP_T + 2)
    for a in (40, -40, 140, -140):
        c = (52 * math.cos(math.radians(a)), ABD_Y + 52 * math.sin(math.radians(a)))
        part -= bd.Pos(c[0], c[1], CAP0 + CAP_T / 2) * bd.Cylinder(14, CAP_T + 2)
    from real.encos import rear_angles
    for d in rear_angles("A13720"):                                      # 20 x M4 on 155 into the rear face, where the
        a = math.radians(d)                                               # vendor's are (uneven; drive frame y = -y here)
        part -= bd.Pos(77.5 * math.cos(a), ABD_Y - 77.5 * math.sin(a), CAP0 + CAP_T / 2) * bd.Cylinder(2.25, CAP_T + 2)
    # (2026-11-29) the rotation drive's rear cover stands 14 mm proud of its bolt face: a boss down round it
    from real import harness as HN
    part += HN.rear_boss("drop rotation", 85.0)
    # (2026-12-01) clear of the bracket's cup rim (y .. 139) down to abduction -12 (+3 margin): its swept band cut
    blk = bd.Pos(-16.0, (HUB_Y0 + HUB_Y1 + 1.0) / 2, ZS) * bd.Box(14.0, HUB_Y1 + 2.0 - HUB_Y0, 2 * HUB_R + 2.0)
    for a in range(0, 16, 3):
        part -= about_abduction(a) * blk
    # Keep the ligament between the hub and both gussets continuous.
    for i in range(12):                                                   # 12 x M5 on 100 into the X15 output, heads behind
        a = math.radians(30 * i + 15)
        y, z = ABD_Y + 50 * math.cos(a), ZS + 50 * math.sin(a)
        part -= _xcyl(2.75, BP0 - BP_T - 1, XO + 1, y, z) + _xcyl(4.75, BP0 - BP_T - 1, BP0 - BP_T + 5.5, y, z)
    part -= _xcyl(22.0, BP0 - BP_T - 1, XO + 1)                           # the X15's bore: the arm's harness
    return part


ELB_Z = ROT_Z - 97.0                      # elbow axis (y) height at the zero pose
# (2026-12-01, layout C, locked by the user over the flipped elbow A and layout B) the elbow X15 stands OUTBOARD on an
# L humerus, its output face at EY facing -y; the forearm line runs 18 mm INBOARD of the abduction axis (FY = EY - 78):
# at -78 (the first redraw) the forearm met the hips standing, at -18 it clears them from abduction ~5 deg (4.1 mm;
# 20.8 at 8). Hang needs measured on it (scratchpad measure_arm.py): flexion 2.51, abduction 2.75, rotation 2.31,
# elbow 2.67 N.m/kg; the flipped A (forearm 98 outboard) was 2.45 / 2.63 / 2.11 / 2.56.
EY = ABD_Y + 60.0                         # elbow output face (faces -y); body y 285 .. 354, its connector boss to 375
TP0, TP_T = ROT_Z - 11.0, 10.0            # top plate z 225 .. 235, 1 mm under the rotation actuator's face
YP_T = 8.0                                # yoke plates: inboard y 217..225, outboard y 309.5..317.5


X15_L = 69.0                              # RMD-X15-P20-450 barrel length (output face .. rear face)


def x15():
    """MyActuator RMD-X15-P20-450, from its 2D drawing (2026-04-22), output face at z = 0, body z < 0:
    output flange 115 proud 3 (12 x M5 on 100), housing front 144 to 13 (16 x M5 on 154), barrel 166
    to 69 (rear face: 12 x M5 on 157), the connector boss 124 to 90, a 21.5 bore through"""
    b = bd.Pos(0, 0, -1.5) * bd.Cylinder(57.5, 3) + bd.Pos(0, 0, -8) * bd.Cylinder(72, 10)
    b += bd.Pos(0, 0, -(13 + X15_L) / 2) * bd.Cylinder(83, X15_L - 13) + bd.Pos(0, 0, -(X15_L + 90) / 2) * bd.Cylinder(62, 90 - X15_L)
    for i in range(9):                                                    # fins round the barrel
        b -= bd.Pos(0, 0, -18 - 5 * i) * (bd.Cylinder(84, 2.5) - bd.Cylinder(80, 2.5))
    for n, pcd, z in ((12, 100, 0), (16, 154, -3)):
        for i in range(n):
            a = 2 * math.pi * (i + 0.5) / n
            b -= bd.Pos(pcd / 2 * math.cos(a), pcd / 2 * math.sin(a), z - 4.5) * bd.Cylinder(2.5, 9)
    for i in range(12):
        a = 2 * math.pi * (i + 0.5) / 12
        b -= bd.Pos(78.5 * math.cos(a), 78.5 * math.sin(a), -X15_L + 4.5) * bd.Cylinder(2.5, 9)
    return b - bd.Pos(0, 0, -45) * bd.Cylinder(10.75, 92)


def elbow_actuator():
    return loc((0.0, EY, ELB_Z), (0, -1, 0)) * x15()


@machined
def humerus():
    """(layout C) an L under the rotation output: the top plate out over the X15 and a 16 mm plate down its rear face"""
    yo = EY + X15_L
    hub = bd.Pos(0, ABD_Y, ROT_Z - 1.0) * bd.Cylinder(34, 2.0)                     # on the rotation output only (r < 35)
    # an L: no inboard plate (the user's call, 2026-11-26) -- the elbow X15 hangs on its rear face from a
    # 16 mm outboard plate (its connector boss through the plate's bore); a gusset behind ties the corner
    ot = 16.0
    # the front edge reaches x 75 outboard of the forearm (y > EY + 37; inboard it stays at 55, the forearm's
    # side arms pass there at full flexion): FEA put the 450 N.m's peak on that front corner
    # (no coincident faces between the plates: OCC's union dropped up to 18 cm3 of their overlap)
    top = bd.Pos(0, 0, TP0) * bd.extrude(hull(C(0, ABD_Y, 46), R(-94, 55, EY - YP_T, yo + ot - 0.5)) + R(50, 75, EY + 37, yo + ot - 0.5), amount=TP_T)
    # A continuous lower skin stiffens the rotation flange. Relieve the elbow barrel.
    skin = bd.Pos(0, 0, TP0 - 7) * bd.extrude(hull(C(0, ABD_Y, 45), R(-85, 45, EY - YP_T, yo + ot - 1)), amount=9)
    skin -= _ycyl(86.0, EY - 3, yo + 1, 0, ELB_Z)
    top += skin
    side = hull(C(0, ELB_Z, 88), R(-94, 75, TP0 + 3, TP0 + TP_T - 0.5))          # r 88: 6.75 mm outside the M5 holes
    outb = _xz(side, yo, ot)
    gus = _yz(bd.Polygon((EY + 5, TP0 + 3), (yo + 3, ELB_Z + 10), (yo + 3, TP0 + 3), align=None), -86, 8)   # CCW: extrudes x -94..-86
    # a lip outside the plate along its top (FEA: the 450 N.m bent the top/outboard corner, 293 MPa): the corner
    # becomes a box; inside it the X15's barrel leaves no room, outside nothing passes under z 236
    lip = _xz(R(-94, 75, TP0 - 14, TP0 + TP_T), yo + ot - 1, 13)
    outb, gus, lip = (bd.fillet(p.edges(), 2.0) for p in (outb, gus, lip))
    part = hub + top + outb + gus + lip
    # Ribs under the top flange follow the elbow barrel; keep its rotary envelope clear.
    for x in (-50.0, 50.0):
        rib = bd.Pos(x, (ABD_Y + yo + ot) / 2, TP0 - 11) * bd.Box(10, yo + ot - ABD_Y, 28)
        # Right edge (positive x): shorten the rib where the forearm sweeps at -100 degrees.
        rib -= bd.Pos(50, EY - 70, TP0 - 20) * bd.Box(20, 138, 50)
        rib -= _ycyl(86.0, EY - 3, yo + 1, 0, ELB_Z)
        part += rib
    # outboard plate: the bore for the X15's connector boss (124) and the harness, its rear face 12 x M5 on 157
    part -= _ycyl(63.5, yo - 1, yo + ot + 1, 0, ELB_Z)
    for i in range(12):
        a = 2 * math.pi * (i + 0.5) / 12
        x, z = 78.5 * math.cos(a), ELB_Z + 78.5 * math.sin(a)
        part -= _ycyl(2.75, yo - 1, yo + ot + 1, x, z)
        # Open the two upper screw seats through the reinforcing lip from outside.
        part -= _ycyl(5.25, yo + ot, yo + ot + 14, x, z)
    for pcd, a0 in ((40.0, 90), (50.0, 150)):                              # 3 x M5 on 40 + 3 on 50 into the rotation output
        for i in range(3):
            a = math.radians(120 * i + a0)
            x, y = pcd / 2 * math.cos(a), ABD_Y + pcd / 2 * math.sin(a)
            part -= bd.Pos(x, y, TP0 + 2) * bd.Cylinder(2.75, 24)
            if pcd > 45:                                                   # (the 40's heads stand under the plate: a
                part -= bd.Pos(x, y, TP0 - 1.5) * bd.Cylinder(4.75, 12.5)     # counterbore there cut into the dowel hole)
    for i in range(3):                                                     # 3 x 6 dowels on 54.4 (vendor STEP)
        a = math.radians(120 * i + 90)
        part -= bd.Pos(27.2 * math.cos(a), ABD_Y + 27.2 * math.sin(a), TP0 + 2) * bd.Cylinder(3.0, 24)
    return part


# ---- forearm, wrist and hand (2026-12-01 redraw; hang needs measured on the candidate geometry, scratchpad
# measure_arm.py). The forearm line runs 63 mm INBOARD of the abduction axis (a shift along the elbow axis: the elbow's
# motion is unchanged, the hand 63 mm nearer v2's line): the forearm-roll drive sits beside the X15 instead of under it,
# elbow -> roll output 75 mm (was 154). The wrist keeps the gimbal (two AKE90-8, each with an RB5013 in front of its
# output and torque pins), but the deviation drive now stands IN FRONT of the wrist centre, its output facing back, so
# the finger comes up to 68 mm under W (was 97, under the drive's body): the hang's wrist torque 1.38 -> ~1.1 N.m/kg.
FY = EY - 78.0                            # the forearm / hand line (y): the wrist link's bearing cup (r 76) 2 mm clear of
                                          # the X15 (y 225 ..) at 78 (63 put it 13 mm into the X15 under the elbow)
FR_Z = ELB_Z - 75.0                       # forearm roll output face (down); AK80-64 body z FR_Z .. FR_Z + 61.9, its top
                                          # 13 under the elbow axis, 3 mm inboard of the forearm's hub ring (y 214)
FL_T = 8.0
BK1 = EY - YP_T - 2.0                     # the hub ring on the X15 output: y 214 .. 225
AK80 = (49.0, 61.9, 17.7)                 # CubeMars AK80-64 (vendor STEP): body r, length, output disc r
AK80_OUT = (6, 28.0)                      # output 6 x M4 on 28 + 2 x 3 dowels on 28 between them (vendor STEP; was 32)
AK80_M3 = (8, 89.0, 8.0)                  # 8 x M3 on 89, axial, into the front shoulder (r 40 .. 48.5, 8 behind the
                                          # output face, 8 deep): the forearm's inner flange under it (vendor STEP
                                          # 2026-12-01; the drawing had radial M3, which the drive does not have)
# the forearm bearing (as 2026-11-30, now KD045XP0 round the smaller drive): its inner ring on the forearm's sleeve over
# the drive (a ledge under it, a ring nut M114 x 1 over it), its outer ring in the wrist link's cup; the bearing sits
# above the drive's radial screws
FB = (57.15, 69.85, 12.7)
FB_Z0 = FR_Z + 3.0                        # the bearing z FR_Z + 3 .. 15.7: its cup (to 17.2) passes under the forearm's hub ring (r 55, from FR_Z + 20)
FB_CUP = (76.0, 66.0)
SL1 = FR_Z + 64.0                         # the sleeve's top (it carries the ring plate)
RP = (FR_Z + 56.0, 8.0)                   # the ring plate (sleeve -> side arms), over the radial screws: z, thickness
ARM_X = (54.0, 61.0)                      # side arms |x| (into the hub ring, r 55)


def ak80_env():
    """AK80-64 envelope, drive frame (z its axis, z 0 the output face, body z < 0)"""
    # the vendor STEP's profile: output disc r 17.7 (0 .. -1), front r 40 (.. -8), body r 49 (.. -50.7), rear r 35.5
    prof = ((0.0, -1.0, AK80[2]), (-1.0, -8.0, 40.0), (-8.0, -50.7, AK80[0]), (-50.7, -AK80[1], 35.5))
    return sum((bd.Pos(0, 0, (a + b) / 2) * bd.Cylinder(r, a - b) for a, b, r in prof[1:]),
               bd.Pos(0, 0, -0.5) * bd.Cylinder(prof[0][2], 1.0))


def roll_actuator():
    return loc((0.0, FY, FR_Z), (0, 0, -1)) * ak80_env()


def _zr(r0, r1, z0, z1):
    """a ring on the roll axis (the forearm line), z0 < z1"""
    c = bd.Pos(0, FY, (z0 + z1) / 2) * bd.Cylinder(r1, z1 - z0)
    return c - bd.Pos(0, FY, (z0 + z1) / 2) * bd.Cylinder(r0, z1 - z0 + 1) if r0 else c


def forearm_bearing():
    """the bearing (drawn as one ring), forearm frame"""
    return _zr(FB[0], FB[1], FB_Z0, FB_Z0 + FB[2])


def forearm_bearing_parts():
    """{name: solid}: the ring nut over the bearing's inner ring, forearm frame"""
    nut = _zr(FB[0], 62.0, FB_Z0 + FB[2], FB_Z0 + FB[2] + 3.8)
    for i in range(4):
        nut -= bd.Pos(0, FY, 0) * bd.Rot(0, 0, 45 + 90 * i) * bd.Pos(62, 0, FB_Z0 + FB[2] + 2.8) * bd.Box(5, 5, 2.01)
    return {"forearm bearing nut": nut}


@machined
def forearm():
    hub = _ycyl(55.0, BK1 - 1, EY, 0, ELB_Z) - _ycyl(42.0, BK1 - 2, EY + 1, 0, ELB_Z)   # a ring on the X15's 115 output flange
    arm_sk = R(FY - 40, EY, RP[0], ELB_Z + 20)
    arms = [_yz(arm_sk, ARM_X[1], ARM_X[1] - ARM_X[0]), _yz(arm_sk, -ARM_X[0], ARM_X[1] - ARM_X[0])]
    ringp = bd.Pos(0, 0, RP[0]) * bd.extrude(hull(C(0, FY, FB[0] + 4), R(-ARM_X[1], ARM_X[1], FY - 40, FY + 40)), amount=RP[1])
    arms = [bd.fillet(a.edges(), 2.0) for a in arms]
    sleeve = _zr(AK80[0] + 0.5, FB[0], FR_Z + 1.0, SL1) + _zr(FB[0] - 0.5, FB[0] + 4.0, FB_Z0 - 2.0, FB_Z0)
    # (2026-12-01 machinability) the hub ring and the side arms filled solid between them (x 48 .. 54): a crevice
    # there no tool reaches, and the M5 heads by the arms 0.25 mm from it
    fill = [_yz(R(BK1 - 1, EY, ELB_Z - 20, ELB_Z + 20), sx, 6.0) for sx in (ARM_X[0], -ARM_X[0] + 6.0)]
    part = hub + arms[0] + arms[1] + ringp + sleeve + fill[0] + fill[1]
    part -= _zr(0, AK80[0] + 0.5, FR_Z + 0.5, SL1 + 1)                     # the drive's room
    # an inner flange under the drive's front shoulder (r 41 .. 49.5, FR_Z + 1 .. + 8): 8 x M3 up into it, heads sunk
    part += _zr(41.0, AK80[0] + 1.0, FR_Z + 1.0, FR_Z + 8.0)
    # Interrupted Ø90 g6 locating pilot for the MRA115; clear all eight recessed motor heads.
    part += _zr(41.0, 45.0, FR_Z, FR_Z + 1.1)
    for i in range(AK80_M3[0]):
        a = math.radians(45.0 * i + 22.5)
        x, y = AK80_M3[1] / 2 * math.cos(a), FY + AK80_M3[1] / 2 * math.sin(a)
        part -= bd.Pos(x, y, FR_Z + 4.5) * bd.Cylinder(1.7, 9.0) + bd.Pos(x, y, FR_Z + 2.0) * bd.Cylinder(2.9, 4.2)
    for i in range(6):                                                     # 6 of the X15 output's 12 x M5 on 100
        a = 2 * math.pi * (2 * i + 0.5) / 12
        x, z = 50 * math.cos(a), ELB_Z + 50 * math.sin(a)
        part -= _ycyl(2.75, BK1 - 2, EY + 1, x, z) + _ycyl(4.75, BK1 - 2, BK1 + 3.5, x, z)
        # (2026-12-01 machinability) the counterbore left 0.25 mm to the ring's rim (r 55): beside the side arms the
        # gap to the arm is filled (below), elsewhere the head pocket opens out through the rim
        if abs(math.cos(a)) < 0.9:
            part -= _xz(hull(C(x, z, 4.75), C(62.0 * math.cos(a), ELB_Z + 62.0 * math.sin(a), 4.75)), BK1 - 2, 5.5)
    part -= _ycyl(10.75, BK1 - 2, EY + 1, 0, ELB_Z)                        # the harness through the X15's bore
    # (2026-12-01) no side-arm windows: the arms are 39 mm tall here (FEA: the windows left a 7 mm strip, 2.4 GPa)
    from real import encoders as EN                                    # (2026-12-02) the roll encoder's ring under the sleeve
    return part - EN.ring_holes(*EN.ROLL, phase=0.0)


def about_elbow(q):
    """the elbow at q degrees (- = flexed, forearm forward and up)"""
    return bd.Pos(0, 0, ELB_Z) * bd.Rot(0, q, 0) * bd.Pos(0, 0, -ELB_Z)


WZ = FR_Z - 107.0                         # wrist centre W = (0, FY, WZ): the deviation drive in front, flexed 25 deg up
                                          # (its front-top corner r 122 from W), stays 2 mm under the wrist link's disc
                                          # (z FR_Z - 10; at FR_Z - 100 it met the disc, sweep 2026-12-01)
WT = 8.0                                  # wrist plates
DV_R = 53.75
DXO = 55.0                                # deviation AKE90 output face (faces -x); its body x 55 .. 109.5
DV_O = DXO
GX1 = DXO + 1.0                           # the gimbal's flange on the drive's ring face (local z -1): x 48 .. 56
GX0 = GX1 - WT
GY0, GY_T = FY + DV_R + 2.0, 12.0         # gimbal side plate, outboard of the deviation body
XB = (25.0, 40.0, 13.0, 29.5, 34.5)       # RB5013: bore r, outer r, width, inner-ring shoulder r max, outer-ring ledge r min
XB_CUP = 45.0
XB_G = (0.2, 1.2, 1.0)
# (2026-12-02, fix4) the output encoders are RLS AksIM-2 MB080 kits inside the RB5013 cups (encoders.py): ring on the
# turning plate's face, ring 2 + ride 0.2 + readhead 5.2 + the spiral ring's groove before the bearing
ENC_GAP = 10.6                            # the turning plate's face to its RB5013 (was 3.4): ring 2, ride 0.2,
                                          # readhead 5.2, 0.4, a 1.4 mm wall behind the spiral ring's groove 1.4
ENC_HUB = 27.4                            # the hub through the ring (its 55 H7 bore); the inner ring's land r 25 .. 27.4
FB0 = GY0 + GY_T + ENC_GAP                # flexion bearing's inboard face (its cup, bearing, flange and drive 6 mm outboard)
FX_Y = FB0 + XB[2] + WT - 1.0             # flexion AKE90 output face (faces -y)
XE = GX0 - XB[2] - sum(XB_G)              # the deviation cup's back end (x 32.6): the finger's body passes 45 mm under it
HB = (XE + sum(XB_G) - ENC_GAP - 10.0, XE + sum(XB_G) - ENC_GAP)   # the hand's back plate (x 15.6 .. 25.6): behind the
                                          # deviation cup, the hub's way out; its front face the encoder ring's base
NODE_C = (-5.0, FY - 15.0, WZ - 68.0 + 57.5)   # the gauge node on the ring plate's inboard face, over the finger body
TPIN = (0.0, 180.0)
TDEV = 20.0                               # the deviation's pair turned (deg): clear of the hand's roof, straight in from behind


def wrist_actuators():
    from real.calf import ake90_env
    e = ake90_env((0, 0, 0), (0, 0, 1))
    return {"wrist flexion": loc((0.0, FX_Y, WZ), (0, -1, 0)) * e, "wrist deviation": loc((DXO, FY, WZ), (-1, 0, 0)) * e}


def _ax(axis, r, a0, a1, c):
    """a cylinder on an x or y axis through c: (y, z) for 'x', (x, z) for 'y'"""
    return _xcyl(r, a0, a1, *c) if axis == "x" else _ycyl(r, a0, a1, *c)


def _axr(axis, r0, r1, a0, a1, c):
    s = _ax(axis, r1, a0, a1, c)
    return s - _ax(axis, r0, a0 - 0.5, a1 + 0.5, c) if r0 else s


def _ring8(axis, c, y0, y1, head=None):
    """8 x M4 on 73.5 through a plate normal to axis ('x' or 'y') at centre c, thickness y0..y1; head = (a0, a1):
    counterbores for their socket heads"""
    cut = None
    for i in range(8):
        a = math.radians(45 * i + 22.5)
        u, v = 36.75 * math.cos(a), 36.75 * math.sin(a)
        p = (c[0] + u, c[2] + v) if axis == "y" else (c[1] + u, c[2] + v)
        h = _ax(axis, 2.25, y0, y1, p)
        if head:
            h += _ax(axis, 3.15, head[0], head[1], p)          # (2026-12-02) small-head M4 (head <= 6): a 7.5 counterbore
                                                               # reached r 40.5, past the cup's r 40 bore: no tool got to it
        cut = h if cut is None else cut + h
    return cut


XB_BORE = 32.0


def _cup(axis, c, a_fl, d):
    """the RB5013's cup on a flange face at a_fl, the ring toward d (+1 / -1): (its wall, the spiral ring's groove to cut)"""
    w, g = XB[2], XB_G
    lo, hi = sorted((a_fl, a_fl + d * (w + sum(g))))
    g0, g1 = sorted((a_fl + d * (w + g[0]), a_fl + d * (w + g[0] + g[1])))
    return _axr(axis, XB[1], XB_CUP, lo, hi, c), _axr(axis, XB[1] - 1.0, XB[1] + 1.2, g0, g1, c)


CLIP = (48.52 / 2, 0.99)                  # Smalley VSM-50 spiral ring (50 mm shaft, ring 0.79): groove r, width
VH550 = (143.21 / 2, 1.70)                # Smalley VH-550 spiral ring (5.500 in bore): groove r, width (mm)


def _clip(axis, c, a0):
    """the shaft ring's groove on a hub of the bearing's bore, from the inner ring's face a0 outward (+): a Smalley
    VSM-50 (catalogue: groove dia 48.52, width 0.99; groove yield 18.0 kN). (2026-12-03: was drawn 1.2 wide to
    dia 47.6 as 'DIN 471', which wants 47.0 x 2.15 -- its floor (r 23.5) would meet the torque pins' slots (pins
    on r 20, shank 6), so the light spiral ring with the shallow groove; 1.06 mm stands between them.)"""
    return _axr(axis, CLIP[0], XB[0] + 0.5, a0, a0 + CLIP[1], c)


def _pin_slots(axis, c, a0, a1, h0, h1):
    """the two torque pins' radial slots (shank 6, 0.8 mm of float) through a0..a1, their heads' (10) h0..h1"""
    cut = None
    for t in TPIN:
        sg = math.cos(math.radians(t))
        u, us = c[0] + 20 * sg, c[0] + 19.8 * sg                           # slot r 16.4 .. 23.2 (2026-12-03: was
        if axis == "y":                                                    # 16.5 .. 23.5; 1.06 mm under the ring's
            s = bd.Pos(us, (a0 + a1) / 2, c[1]) * bd.Box(6.8, a1 - a0, 6.1) + bd.Pos(u, (h0 + h1) / 2, c[1]) * bd.Box(12, h1 - h0, 10.5)
        else:                                                              # groove now). flexion: radial along x
            s = bd.Pos((a0 + a1) / 2, us, c[1]) * bd.Box(a1 - a0, 6.8, 6.1) + _xcyl(5.6, h0, h1, u, c[1])
        cut = s if cut is None else cut + s
    return cut


@machined
def wrist_link():
    top0 = FR_Z - 2.0 - WT                                                 # z FR_Z - 10 .. - 2, under the roll output
    yr = FX_Y + 1.0                                                        # the flexion drive's ring face
    yf = yr - WT                                                           # the flange's inboard face
    yc = FB0 - sum(XB_G)                                                   # the cup's inboard end (1 mm off the gimbal)
    top_sk = hull(C(0, FY, 40), R(-45, 45, yc, yr))
    hub = bd.Pos(0, FY, FR_Z - 5) * bd.Cylinder(30, 10)                    # on the roll output
    top = bd.Pos(0, 0, top0) * bd.extrude(top_sk, amount=WT)
    down = _xz(hull(C(0, WZ, 47), R(-45, 45, top0, top0 + WT)), yf, WT)
    rib = _xz(R(-11, 11, WZ + 40, top0 + 1), yc, yf - yc)
    top, down = bd.fillet(top.edges(), 2.0), bd.fillet(down.edges(), 2.0)
    cup, gr = _cup("y", (0, WZ), yf, -1)
    part = hub + top + down + rib + cup
    part -= _ycyl(XB_BORE, yf - 1, yr + 1, 0, WZ) + _ring8("y", (0, 0, WZ), yf - 1, yr + 1, head=(yf - 1, yf + 4.0)) + gr
    for i in range(AK80_OUT[0]):                                           # 6 x M4 into the roll output
        a = math.radians(60 * i + 30)
        x, y = AK80_OUT[1] / 2 * math.cos(a), FY + AK80_OUT[1] / 2 * math.sin(a)
        part -= bd.Pos(x, y, top0 + 5) * bd.Cylinder(2.25, 30) + bd.Pos(x, y, top0 + 1.5) * bd.Cylinder(3.75, 4)
    for a in (60.0, 240.0):                                                # its 2 x 3 dowels, between the M4
        part -= bd.Pos(14.0 * math.cos(math.radians(a)), FY + 14.0 * math.sin(math.radians(a)), FR_Z - 3.0) * bd.Cylinder(1.5, 6.0)
    # the forearm bearing's cup: a disc (six windows between the spokes), the wall, the ledge under the outer ring,
    # the spiral ring's groove over it
    zc = top0 + WT
    disc = _zr(0, FB_CUP[0], top0, zc)
    win = _zr(36.0, FB_CUP[1] - 2, top0 - 1, zc + 1) - bd.Pos(0, 0, top0 - 1) * bd.extrude(top_sk, amount=WT + 2)
    for i in range(6):
        win -= bd.Pos(0, FY, (top0 + zc) / 2) * bd.Rot(0, 0, 60 * i) * bd.Pos(55, 0, 0) * bd.Box(50, 14, WT + 4)
    disc -= win
    # (2026-12-03) the ring is a Smalley VH-550 (light duty, 5.500 in bore; catalogue: groove dia 5.638 in, width
    # .067 in): its groove 1.70 wide to dia 143.21 (was 1.2 to 142.5, no catalogue ring fits that); the cup 0.5 taller
    # so 1.5 mm still stands over it
    g0 = FB_Z0 + FB[2] + 0.2
    part += disc + _zr(FB[1], FB_CUP[0], zc, g0 + VH550[1] + 1.5) + _zr(FB_CUP[1], FB[1] + 0.5, zc, FB_Z0)
    part -= _zr(FB[1] - 1, VH550[0], g0, g0 + VH550[1])
    part -= _ycyl(XB[1], yc - 1, yf, 0, WZ)
    # (2026-12-01) above top0 nothing reaches past r 89 of the roll axis (y 236 at zero roll): the X15's barrel
    # (y 238 .., its bottom z top0 + 2) stays clear at any roll; a block under the top plate ties it to the flange
    part -= _zr(89.0, 160.0, top0, top0 + WT + 12.0)
    part += _xz(R(-30, 30, top0 - WT, top0 + 0.5), FY + 63.0, yf - FY - 63.0 + 1.0)
    from real import encoders as EN                                    # (2026-12-02) the flexion readhead in the cup's
    hood, room = EN.housing(*EN.WFL, z_end=ENC_GAP - sum(XB_G) + 3.0)  # gimbal end (up); the roll readhead in the top plate
    rh, rr = EN.housing(*EN.ROLL, z_end=3.5)
    # (2026-12-03) the readhead's cable channel (dia 3.2) ran inside the hood's 3 mm wall and broke out of both faces
    # (0.1-0.2 mm skins): now centred on the readhead room's roof (r 45.5), so half of it opens square into the room,
    # under a boss (r 4) round it
    part += hood + rh + _ycyl(4.0, yc - 3, yc + 6, 0, WZ + 45.5)
    part -= room + rr + _ycyl(1.6, yc - 3, yc + 6, 0, WZ + 45.5)       # the flexion readhead's cable out of the hood (up)
    return part


@machined
def gimbal():
    """an L: the side plate on the flexion bearing's inner ring (outboard of the deviation body), the flange on the
    deviation drive's ring face (the drive in front), its cup behind it (toward W) for the deviation bearing"""
    ys = GY0 + GY_T
    hub = _ycyl(ENC_HUB, ys - 1, FB0, 0, WZ) + _ycyl(XB[0], FB0 - 0.5, FX_Y - 1.0, 0, WZ)
    side = _xz(hull(C(0, WZ, 45), R(GX0, GX1, WZ - 45, WZ + 45)), GY0, GY_T)   # r 45: it carries the encoder ring (r .. 40)
    flange = _yz(hull(C(FY, WZ, 45), R(FY + 20, GY0 + 3, WZ - 45, WZ + 45)), GX1, WT)
    side, flange = bd.fillet(side.edges(), 2.0), bd.fillet(flange.edges(), 2.0)
    cup, gr = _cup("x", (FY, WZ), GX0, -1)
    from real import encoders as EN
    hood, room = EN.housing(*EN.WDEV, z_end=XE - HB[1] + 3.0)          # the deviation readhead behind the RB5013
    part = hub + side + flange + cup + hood
    part -= _xcyl(XB_BORE, GX0 - 1, GX1 + 1, FY, WZ) + _ring8("x", (0, FY, WZ), GX0 - 1, GX1 + 1, head=(GX0 - 1, GX0 + 4.0)) + gr
    part -= _clip("y", (0, WZ), FB0 + XB[2])
    part -= _pin_slots("y", (0, WZ), GY0 - 1, FX_Y, GY0 - 1, GY0 + 5.0)
    return part - room - EN.ring_holes(*EN.WFL)


def wrist_bearings():
    """{name: (arm frame index, solid)}: the two RB5013s (5 wrist link, 6 gimbal) and the torque pins (6 gimbal, 7 hand)"""
    def pins(axis, c, h0, h1, s1):
        out = None
        for t in TPIN:
            p = (c[0] + 20 * math.cos(math.radians(t)), c[1])
            q = _ax(axis, 5.0, min(h0, h1), max(h0, h1), p) + _ax(axis, 3.0, min(h1, s1), max(h1, s1), p)
            out = q if out is None else out + q
        return out
    return {"wrist flexion bearing": (5, _axr("y", XB[0], XB[1], FB0, FB0 + XB[2], (0, WZ))),
            "deviation bearing": (6, _axr("x", XB[0], XB[1], GX0 - XB[2], GX0, (FY, WZ))),
            "wrist flexion torque pins": (6, pins("y", (0, WZ), GY0 + 0.5, GY0 + 5.0, FX_Y)),
            "deviation torque pins": (7, about_deviation(TDEV) * pins("x", (FY, WZ), HUBX[0] + 0.5, HUBX[0] + 5.0, DXO))}


HUBX = (HB[1] - 3.4, DXO - 1.0)           # the hand's hub: its shoulder behind the inner ring .. 1 mm off the output
FZ = WZ - 68.0                            # finger axis (y): its body's top passes 45.3 mm from W under the cup's back end
FO_Y = FY - 6.0                           # finger output face (faces +y); housing ring face at FO_Y - 6, body to FO_Y - 67
HOOK_B, HOOK_LIP, HOOK_T, HOOK_W = 110.0, 40.0, 12.0, 65.0
# (2026-12-23) the finger's bearing: one RB5013 in the hand's sleeve, between the drive and the hook, as at the wrist
# (it replaces the two outboard bearings on a hook-long spindle, whose housing ran through the gimbal's cup and side
# plate at every pose and closed the hand round a hook that could not be put in). All y from FO_Y.
FM = 29.0                                 # the drive's output face, inboard of FO_Y
FBR = (-25.5, -12.5)                      # the bearing: as far out as the deviation's encoder ring (r 40 round W) lets it
FCL = (28.8, 3.0, 12.0, (90.0, 210.0, 330.0))   # steel clamp disc behind the inner ring: r, thickness, 3 x M4 on r, at deg
FPIN = (30.0, 150.0, 270.0)               # the three torque pins on the output's 3 x M4 on 30, clear of the ratchet


def finger_actuator():
    """AK60-39 envelope: output disk 54 proud 6 of the housing ring, body 79, the rear cover 57 x 6 with its
    power and CAN sockets on the rim (vendor STEP)"""
    return bd.Pos(0, -FM, 0) * (_ycyl(27.0, FO_Y - 6, FO_Y, 0, FZ) + _ycyl(39.5, FO_Y - 61, FO_Y - 6, 0, FZ) + _ycyl(28.5, FO_Y - 67, FO_Y - 61, 0, FZ))


@machined
def _hand_body():
    """on the deviation bearing's inner ring (inside the gimbal's cup) out to the drive's output (two torque pins).
    The cup's band (r 40 .. 45, x 32.6 .. 48) and the gimbal's flange in front of it leave the hub one way out: BACK,
    through a back plate (x 22 .. 32) round W; from it a ring plate (in the hook's side, on the finger's housing ring)
    and a sleeve round the finger body. (2026-12-01: no front web -- the hook closes to -90 through the front-lower
    quadrant, everything there stays inside r 47 of the finger axis.)"""
    hub = _xcyl(XB[0], GX0 - XB[2] - 0.5, HUBX[1], FY, WZ) + _xcyl(ENC_HUB, HUBX[0], GX0 - XB[2] - 0.3, FY, WZ)
    # back plate: round W (r 38, the readhead's tab over it), down beside the finger body (its room trims it)
    bp = hull(C(FY, WZ, 42), R(FY - 10, FY + 10, WZ + 30, WZ + 52)) + R(FY - 50, FY - 6, WZ - 44, WZ)   # r 42: the encoder ring
    back = _yz(bp, HB[1], HB[1] - HB[0])
    for r in (1.5, 0.8):                                                  # (r 42: its circle meets the side block's
        try:                                                              # corner in a short step a 1.5 fillet can't take)
            back = bd.fillet(back.edges(), r)
            break
        except ValueError:
            continue
    # the ring plate: from the back plate (under the cup, ~1 mm off its band) to the finger's ring, up to the node
    rp = R(HB[0], HB[1], WZ - 46, WZ + 12) + hull(R(HB[0], HB[1], WZ - 52, WZ - 46), R(XE - 0.6, GX0 + 1, WZ - 52, WZ - 48),
                                                C(0, FZ, 46), C(-35.0, FZ + 64.0, 4.0),
                                                R(NODE_C[0] - 13, NODE_C[0] + 14, NODE_C[2] - 11, NODE_C[2] + 11))
    ringp = bd.fillet(_xz(rp, FO_Y - 6, 6).edges(), 1.5)
    # behind the drive's plate the sleeve is open at the top; round the bearing it is whole (the node over it)
    yp = FO_Y - FM                                                        # the drive's plate: yp - 6 .. yp
    # (r 51 behind the hook's palm: it sweeps r 49 from y FO_Y - 26 out), open at the top right for the deviation cup
    sleeve = _ycyl(47.0, yp - 26, FO_Y - 3, 0, FZ) + _ycyl(51.0, yp - 12, FO_Y - 27.5, 0, FZ)
    sleeve -= _xz(R(-22, 22, FZ + 30, FZ + 90), yp - 36, 30) + _xz(R(22, 60, FZ + 15, FZ + 60), yp - 36, 30)
    part = hub + back + ringp + sleeve
    part += _ycyl(41.0, yp - 6, FO_Y + FBR[0], 0, FZ)
    part -= _ycyl(40.5, yp - 70, yp - 6, 0, FZ)                         # the finger body's room
    part -= _ycyl(28.0, yp - 7, FO_Y + 1, 0, FZ)
    part -= _ycyl(37.3, yp, FO_Y + 1, 0, FZ)                              # the outer ring's ledge stands past the M3 heads
    part -= _ycyl(XB[1], FO_Y + FBR[0], FO_Y + 1, 0, FZ)
    g0 = FO_Y + FBR[1] + XB_G[0]                                          # the outer ring's spiral ring, as in _cup()
    part -= _axr("y", XB[1] - 1.0, XB[1] + 1.2, g0, g0 + XB_G[1], (0, FZ))
    for i in range(8):                                                    # 8 x M3 on 68, countersunk (vendor STEP: on
        x, z = _pol(34.0, 45 * i + 22.5, FZ)                              # 71 sit the housing's own counterbored screws)
        part -= _ycyl(1.7, yp - 7, yp + 1, x, z)
        part -= bd.Pos(x, yp - 0.75, z) * bd.Rot(-90, 0, 0) * bd.Cone(1.7, 3.2, 1.5)
    # the latch's lug at the back-top of the finger and a bridge round the hook's boss (outside r 37 of the finger
    # axis: the hook and its ratchet sweep inside 34) from the ring plate to it
    lug = _xz(R(-48, -13.5, FZ + 30, FZ + 53), PAWL["lug_y"][0], PAWL["lug_y"][1] - PAWL["lug_y"][0])
    # over the pawl (it spans z FZ + 18 .. 59 there): a roof plate from the ring plate out to the lug, the lug run up to it
    bridge = _xz(R(-48.0, -22.0, FZ + 60.0, FZ + 68.0), FO_Y - 6, PAWL["lug_y"][1] - FO_Y + 6)
    bridge += _xz(R(-48.0, -22.0, FZ + 44.0, FZ + 61.0), PAWL["lug_y"][0], PAWL["lug_y"][1] - PAWL["lug_y"][0])
    part += lug + bridge
    # (fix 7) the solenoid's threaded wall, the roof run out to it and on the other side to the spring seat
    y1, (sx0, sx1) = PAWL["lug_y"][1], SOL["wall"]
    part += _xz(R(sx0, sx1, FZ + 43.0, FZ + 68.0), FO_Y + 8.5, y1 - FO_Y - 8.5)
    part += _xz(R(sx0, SOL["seat"] + 5.0, FZ + 60.0, FZ + 68.0), FO_Y - 6, y1 - FO_Y + 6)
    part += _xz(R(SOL["seat"], SOL["seat"] + 5.0, FZ + 47.0, FZ + 61.0), PAWL["y"][0] - 1, y1 - PAWL["y"][0] + 1)   # 2 mm under the pocket
    part -= _sol_x(SOL["bush"][0] - 0.4, sx0 - 1, sx1 + 1)                # 3/8-32 UNEF: tap drill 8.7
    part -= _sol_x(2.6, SOL["seat"] - 0.5, SOL["seat"] + 3.0)             # spring pocket
    part -= _clip("x", (FY, WZ), GX0)
    # the deviation's encoder ring, readhead and cup (band r .. 45) turn here, all round the hub (2026-12-23: from the
    # back plate's face, was from the cup only: the sleeve stood in the encoder ring)
    part -= _axr("x", ENC_HUB, 46.5, HB[1], GX0 + 1.0, (FY, WZ))
    # (2026-12-02) under the band the finger sleeve's top was left a 0.1-0.3 mm ridge between that cut and the finger
    # body's room: the sleeve is cleared there (the ring plate, y FO_Y - 6 .., keeps its bar)
    part -= _axr("x", 30.0, 49.0, XE - 0.5, GX0 + 1.0, (FY, WZ)) & _ycyl(47.5, yp - 27, yp - 6, 0, FZ)
    # (2026-12-23) the heads' pockets go out through the back plate: it had closed the pins' way in
    part -= about_deviation(TDEV) * _pin_slots("x", (FY, WZ), HUBX[0] - 1, HUBX[1] + 1, HB[0] - 1, HUBX[0] + 5.0)
    from real import encoders as EN
    part -= EN.ring_holes(*EN.WDEV, phase=0.0)                           # (2026-12-03) clocked half a pitch: one M2.5
    # sat 0.55 mm off the ring plate's step at y 195; now straight down and every 45 deg
    # the gimbal's readhead hood (up, x HB[1] + 0.5 .. XE) turns past the hand with the deviation: cleared round it
    part -= bd.Location(bd.Plane(origin=(HB[1], FY, WZ), x_dir=(0, 0, 1), z_dir=(1, 0, 0))) * EN._sector(40.5, 49.5, 0.2, XE - HB[1] + 1.0, 180.0)
    # (2026-12-03, fix 8) opened past +15 the ratchet's first tooth (r 31 .. 34) grazed the back plate's lower corner
    # (14 mm3 at +20): cleared to r 35 round the finger axis from 1 mm before the ratchet out through the plate's edge
    part -= _ycyl(RT["r"][1] + 1.0, RT["y"][0] - 1.0, FY + 45.0, 0, FZ)
    # (2026-12-03, fix 9) the sleeve's ends made radial (square corners, no knife edges): left, the box cut's x -22
    # face met the r 47 outside at 62 deg -> cleared 90 .. 122.9 deg (the ray through its inner corner); right, the
    # deviation cup's clearance left a slot with 38 / 57 deg edges -> the arc 25 .. 48 deg cleared where it runs
    part -= _fwedge(90.0, 122.9, yp - 27.0, yp - 6.0)
    part -= (_fwedge(25.0, 48.0, yp - 27.0, FO_Y - 6.0) + _xz(R(HB[1], 60, FZ + 27, FZ + 45), yp - 27.0, FM + 15.0)
             - _ycyl(XB[1], yp - 6.0, FO_Y - 5.0, 0, FZ))
    part -= _fwedge(48.0, 60.0, yp - 27.0, FO_Y + 1.0) & _axr("y", XB[1] - 1, 43.0, yp - 27.0, FO_Y + 1.0, (0, FZ))   # a square lip there
    return part


@cache
def hand():
    part = _hand_body()
    # Inboard cheek catches the second end of the pin. The heel stop reacts the
    # tooth moment directly into the cheeks, independently of rod/spring force.
    inner0, inner1 = PAWL["inner_lug"]
    inner = _xz(R(-48, -13.5, FZ + 30.0, FZ + 61.0), inner0, inner1 - inner0)
    heel_stop = _xz(R(-46, -33.5, FZ + 53.2, FZ + 58.8), inner0, PAWL["lug_y"][1] - inner0)
    part += inner + heel_stop
    # Shorten the cantilever from the latch roof to the wrist back plate.
    # This doubler occupies the outer side of the upper hand web, clear of the gauge node.
    doubler = _xz(R(-48, 27, FZ + 49.5, FZ + 66), FO_Y - 6, 20)
    part += bd.fillet(doubler.edges(), 2.0)
    # The pin's bore last, through whatever was added round it, from the ring plate's face out.
    part -= _ycyl(6.0, FO_Y, PAWL["lug_y"][1] + 1, *PAWL["pivot"])
    part -= _ycyl(XB[1] + 0.3, FO_Y, PAWL["lug_y"][1] + 1, 0, FZ)         # the finger bearing goes in past both cheeks
    part -= _ycyl(1.65, PAWL["lug_y"][0] - 1, PAWL["lug_y"][1] + 1, *PIN_SCREW)
    return part


@cache
def finger_drive_parts():
    """{name: (frame, solid)}: the finger's RB5013 (its outer ring under a spiral ring in the hand), the steel disc that
    clamps the inner ring to the hook's shoulder (3 x M4 from outboard) and the torque pins (shoulder 5 x 16, M4).
    Put together from outboard: drive, disc, bearing and its ring, hook, 3 x M4, 3 pins."""
    disc = _ycyl(FCL[0], FO_Y + FBR[0] - FCL[1], FO_Y + FBR[0], 0, FZ)
    pins = None
    for a, b in zip(FPIN, FCL[3]):
        c = _pol(15.0, a, FZ)
        disc -= _ycyl(3.2, FO_Y - 40, FO_Y, *c) + _ycyl(1.65, FO_Y - 40, FO_Y, *_pol(FCL[2], b, FZ))
        q = _ycyl(2.5, FO_Y - FM, FO_Y - FM + 16, *c) + _ycyl(4.5, FO_Y - FM + 16, FO_Y - FM + 19.5, *c)
        pins = q if pins is None else pins + q
    return {"finger bearing RB5013": (7, _axr("y", XB[0], XB[1], FO_Y + FBR[0], FO_Y + FBR[1], (0, FZ))),
            "finger clamp disc": (8, disc), "finger torque pins": (8, pins)}


def _fwedge(a0, a1, y0, y1, r=60.0):
    """a wedge round the finger axis from a0 to a1 deg (from +x toward +z), y0 .. y1"""
    pts = [(0.0, FZ)] + [(r * math.cos(math.radians(a)), FZ + r * math.sin(math.radians(a))) for a in (a0, (a0 + a1) / 2, a1)]
    return _xz(bd.Polygon(*pts, align=None), y0, y1 - y0)


@machined
def hook():
    """the hook on the finger output: web, palm (back 110 under the finger axis) and lip toward -x"""
    y0 = FO_Y + 2.0                                                       # web y 221 .. 233, 2 mm off the hand's ring plate
    web = _xz(hull(C(0, FZ, 30), R(-HOOK_T / 2, HOOK_T / 2 - 4, FZ - 60, FZ - 46)), y0, 12)   # neck flush with the 8 mm palm   # narrow neck: it swings past the hand at -90
    z_top = FZ - 49.0                                                     # palm starts under the hand's sleeve (r 47)
    # Keep the rung seat and the inner wall fixed. Add stock to the unloaded sides.
    wall = 17.0
    seat = FZ - HOOK_B + HOOK_T
    inside = -HOOK_T / 2
    heel = inside + wall
    tip = inside - HOOK_LIP
    outline = bd.Polygon((tip, seat-wall), (heel, seat-wall), (heel, z_top),
                         (inside, z_top), (inside, seat), (tip, seat), align=None)
    shoe = _xz(outline, FY - HOOK_W / 2, HOOK_W)
    shoe = bd.fillet(shoe.edges(), 2.0)
    part = bd.fillet(web.edges(), 2.0) + shoe
    # The hub in the finger's RB5013: its shoulder on the inner ring, the clamp disc behind it. The drive turns it by
    # three shoulder screws in radial slots with 0.1 mm of float each way, so no load reaches the drive's own bearing.
    part += _ycyl(28.0, FO_Y + FBR[1], y0 + 1, 0, FZ) + _ycyl(XB[0], FO_Y + FBR[0] + 0.1, FO_Y + FBR[1] + 1, 0, FZ)
    for a, b in zip(FPIN, FCL[3]):
        slot = bd.Pos(15.0, FO_Y + FBR[0] + 6, FZ) * bd.Box(5.6, 14, 5.2)
        part -= about_finger(-a) * slot + _ycyl(5.0, FO_Y - FM + 16, y0 + 13, *_pol(15.0, a, FZ))
        c = _pol(FCL[2], b, FZ)                                           # 3 x M4 x 25 into the disc
        part -= _ycyl(2.25, FO_Y - 40, y0 + 13, *c) + _ycyl(3.75, FO_Y - 5, y0 + 13, *c)
    part -= ratchet_keys(clearance=True)
    # Blind M4 x 0.7 tap drills and a 4 mm dowel bore from the ratchet seating face.
    for x, z in ratchet_screw_centres():
        part -= _ycyl(1.65, RT["y"][0] - 10.0, RT["y"][0] + 1, x, z)
    x, z = _pol(*RT["dowel"], FZ)
    part -= _ycyl(2.0, RT["y"][0] - 7.0, RT["y"][0] + 1, x, z)
    return part


# (2026-11-30) the finger's holding ratchet. Hanging, the rung's load OPENS the hook (sim, urdf/real at 112 kg: the
# AK60-39 holds 24 N.m with both hooks = 100 % of its rated 24, 55 N.m on one; open it 30 deg and the robot falls),
# so the motor would hold its rated torque for as long as the robot hangs. A steel ratchet sector on the hook's
# outboard face and a spring-loaded pawl on the hand let the hook close freely and stop it opening; a small
# push solenoid (24 V coil, on the hand's gauge node) lifts the pawl to let go. Hanging, the finger can then
# go limp. The hook's own geometry (the RL task's throat / pad numbers) is unchanged.
# Pawl tip near 129 deg (from +x toward +z) round the finger axis: the teeth cover the hook angles where it engages,
# finger -50 .. +5 (the hang holds at about -22). Opening (+finger) turns the sector clockwise into the teeth's
# steep faces. At 120 kg, 3g and a 43.4 mm moment arm the active face carries 4.66 kN.
# (2026-12-01) the latch turned 90 deg about the finger axis, to the back-top of the finger: in front of it the
# deviation bearing's cup (r 40 .. 45 round the deviation axis) now sits where the pawl was; same teeth, same sense
RT = dict(r=(31.0, 34.0), y=(FO_Y + 14.0, FO_Y + 38.0), arc=(80.0, 140.0), pitch=5.0, hub=22.0,
          screws=(78.0, 137.0), dowel=(25.0, 107.5))
# The 24 mm pawl bears on the 130 degree flank after 0.25 degree opening.
PAWL = dict(pivot=(-30.0, FZ + 43.0), y=(FO_Y + 15.0, FO_Y + 39.0), lug_y=(FO_Y + 39.5, FO_Y + 48.5), inner_lug=(FO_Y + 5.0, FO_Y + 13.0))
# (2026-12-03, signed off as fix 7) the release solenoid: Ledex STA 195203-237 (push, 60 deg plunger, AWG 37 =
# 141.9 ohm, 23.8 V continuous; body dia 13.2 x 26.67, bushing 3/8-32 UNEF x 6.35, rod dia 1.59 out 19.05 seated,
# rear 2.77; 25 g) along x behind the pawl in its mid plane, 9 mm over the pivot. Its bushing threads into a 6.5 mm
# wall on the hand. With a 0.30 mm stand-off and 2.5 mm gap, seating lifts the pawl 21.16 degrees.
# The finite rod tip and spring end coil contact the curved tail at different lever arms. A coaxial compression spring on the
# tail's other side (seat at x -16, pocket dia 5.2 x 3) pushes it back. Ledex p. 15: ~1.7 N at 2.5 mm on 16 W
# (48 V straight, 25 % rating), 3.2 N seated; hold at 50 % PWM.
SOL = dict(y=(PAWL["y"][0] + PAWL["y"][1]) / 2, z=FZ + 52.0, wall=(-56.1, -49.6), body=(6.6, 26.67), bush=(4.76, 6.35),
           rod=(0.795, 19.05), rear=(3.0, 2.77), gap=2.5, stand_off=0.30, seat=-16.0)
SPRING = dict(outer=2.39, inner=2.03, free=12.7, rate=0.233, start=-24.03)


PIN_SCREW = (PAWL["pivot"][0] - 7.4, PAWL["pivot"][1] + 7.4)   # M4 beside the pawl pin, on the lug's unloaded side


def _pol(r, a, z0=0.0):
    return (r * math.cos(math.radians(a)), z0 + r * math.sin(math.radians(a)))


def ratchet_screw_centres():
    return [_pol(26.5, angle, FZ) for angle in RT["screws"]]


def ratchet_keys(clearance=False):
    """Two integral steel keys enter radial blind slots in the hook web."""
    seat = RT["y"][0]
    radius = 2.05 if clearance else 2.0
    depth = 7.7 if clearance else 7.5
    slots = []
    for angle in (92.0, 123.0):
        profile = hull(C(*_pol(20.5, angle, FZ), radius), C(*_pol(26.0, angle, FZ), radius))
        slots.append(_xz(profile, seat - depth, depth + 0.2))
    return slots[0] + slots[1]


def ratchet_profile():
    """the steel ratchet sector on the hook's outboard face (drawn at finger 0, as hook()): saw teeth between
    r 31 and 34, each steep face on its low-angle side; two M4 + a dowel into the web"""
    r0, r1 = RT["r"]
    a0, a1 = RT["arc"]
    pts = [_pol(RT["hub"], a1 + 8, FZ), _pol(RT["hub"], a0 - 8, FZ), _pol(r0, a0 - 8, FZ)]
    a = a0
    while a < a1 - 1e-6:                                                   # steep face up at a, ramp down to a + pitch
        # (2026-12-03) a 0.4 mm land on each crest (r 34, 0.3 .. 1.0 deg): the crests were 42 deg knife edges
        pts += [_pol(r0, a, FZ), _pol(r1, a + 0.3, FZ), _pol(r1, a + 1.0, FZ), _pol(r0, a + RT["pitch"], FZ)]
        a += RT["pitch"]
    pts.append(_pol(r0, a1 + 8, FZ))
    sk = bd.Polygon(*pts, align=None)
    roots = [v for v in sk.vertices() if abs(math.hypot(v.X, v.Y - FZ) - r0) < .001
             and a0 - .01 <= math.degrees(math.atan2(v.Y - FZ, v.X)) <= a1 + .01]
    return bd.fillet(roots, .30)


def finger_ratchet():
    sk = ratchet_profile()
    part = _xz(sk, RT["y"][0], RT["y"][1] - RT["y"][0]) + ratchet_keys()
    for x, z in ratchet_screw_centres():
        part -= _ycyl(2.25, RT["y"][0] - 1, RT["y"][1] + 1, x, z)
        # 90 degree countersink, 8.0 diameter at the exposed face, head flush.
        cone = bd.Cone(2.25, 4.0, 1.75)
        part -= bd.Pos(x, RT["y"][1] - 0.875, z) * bd.Rot(-90, 0, 0) * cone
    x, z = _pol(*RT["dowel"], FZ)
    # Loose sector hole lets the radial keys react torque first.
    part -= _ycyl(2.20, RT["y"][0] - 1, RT["y"][1] + 1, x, z)
    return part


def _sol_x(r, x0, x1):
    """a cylinder on the solenoid's axis (x) from x0 to x1"""
    return bd.Pos((x0 + x1) / 2, SOL["y"], SOL["z"]) * bd.Rotation(0, 90, 0) * bd.Cylinder(r, x1 - x0)


def about_pawl(angle):
    x, z = PAWL["pivot"]
    return bd.Pos(x, 0, z) * bd.Rot(0, angle, 0) * bd.Pos(-x, 0, -z)


def finger_latch(lift=0.0):
    """Latch in the hand frame at a prescribed pawl lift (degrees); the finger angle is independent."""
    if lift < 0 or not math.isfinite(lift) or lift > 25:
        raise ValueError("Pawl lift outside the solenoid stroke")
    px, pz = PAWL["pivot"]
    y0, y1 = PAWL["y"]
    # Profile the toe on the actual loaded plane, with 0.25 degree indexing
    # backlash. The face runs from 30% of tooth depth to beyond its crest.
    root, crest = _pol(31.0, 129.75, FZ), _pol(34.0, 130.05, FZ)
    dx, dz = crest[0] - root[0], crest[1] - root[1]
    length = math.hypot(dx, dz)
    nx, nz = dz / length, -dx / length
    def strip(l0, l1, width):
        return bd.Polygon(*[(root[0] + u*dx + v*nx, root[1] + u*dz + v*nz)
                            for u, v in ((l0,0), (l1,0), (l1,width), (l0,width))], align=None)
    nose = hull(C(px, pz, 6.5), strip(.30, 1.16, .35)) & strip(-12,18,60)
    tail = hull(C(px, pz, 6.5), C(px + 2, pz + 12, 3.5))
    # Leave the original cam surface where the solenoid contacts the tail.
    boss = C(px, pz, 10.0)
    profile = nose + tail + R(-33.5, -27.0, FZ + 53.2, FZ + 58.8)
    pawl = _xz(profile, y0, y1 - y0)
    for lo, hi in ((y0, SOL["y"] - 3), (SOL["y"] + 3, y1)):
        pawl += _xz(boss, lo, hi - lo)
    pawl -= _ycyl(6.0, y0 - 1, y1 + 1, px, pz)
    # (2026-12-23) a plain pin put in from outboard (inboard the ring plate closes the bore: it stops the pin there),
    # held by an M4 x 8 button head and a 12 x 1 washer lapping its end. M4 in the end to draw it out.
    lug_end = PAWL["lug_y"][1]
    pin = _ycyl(6.0, FO_Y + 0.3, lug_end - 0.2, px, pz) - _ycyl(1.65, lug_end - 9, lug_end, px, pz)
    retainer = (_ycyl(6.0, lug_end, lug_end + 1.0, *PIN_SCREW) + _ycyl(3.8, lug_end + 1.0, lug_end + 3.2, *PIN_SCREW)
                + _ycyl(1.64, lug_end - 7.0, lug_end + 1.0, *PIN_SCREW))
    x0, (br, bl), (rr, ro) = SOL["wall"][0] - SOL["stand_off"], SOL["body"], SOL["rod"]
    tip = x0 + SOL["bush"][1] + ro - SOL["gap"]                           # engaged: the rod on the pawl, plunger open
    start = SPRING["start"]
    if lift:
        pawl = about_pawl(lift) * pawl
        rod_path = _sol_x(rr, -50, -15)
        coil_path = _sol_x(SPRING["outer"], -50, -15) - _sol_x(SPRING["inner"], -51, -14)
        tip = max(tip, (pawl & rod_path).bounding_box().min.X)
        if tip > x0 + SOL["bush"][1] + ro + 1e-6:
            raise ValueError("Pawl lift exceeds the seated solenoid stroke")
        start = (pawl & coil_path).bounding_box().max.X
    sol = (_sol_x(br, x0 - bl, x0) + _sol_x(SOL["bush"][0], x0, x0 + SOL["bush"][1])
           + _sol_x(SOL["rear"][0], x0 - bl - SOL["rear"][1], x0 - bl) + _sol_x(rr, x0 + SOL["bush"][1] - 1.0, tip))
    spring = _sol_x(SPRING["outer"], start, SOL["seat"] + 3.0) - _sol_x(SPRING["inner"], start - 1, SOL["seat"] + 4.0)
    return {"finger pawl": pawl, "finger pawl pin": pin, "finger pawl retainer": retainer, "finger latch solenoid": sol, "finger latch spring": spring}


# The hook's load cell (docs/superpowers/specs/2026-11-29-electrical-architecture.md, section 5): the rung's
# load reaches the finger only through the web, a flat 12 mm plate (y 221..233) in the hook's own plane, so
# foil gauges bonded on its two flat faces read the in-plane force. Two sections, 8 mm apart, between the
# boss and the neck, each a gauge 4 mm inside both edges, on both faces: 8 gauges, two full bridges (their
# sum the force along the hook, the difference of the two sections' bending the force across it; the
# faces' pair cancels the out-of-plane bend). Their wires run up the web to the hand's gauge node.
GAUGE_Z = (FZ - 36.0, FZ - 44.0)          # the two sections (web x -17.0..15.0 and -13.3..10.6 there)
GAUGE = (5.0, 6.0, 0.2)                   # one foil gauge with its carrier: along x, along z, thickness
NODE = (6.0, 25.0, 20.0)                  # gauge node: STM32G0 + 24-bit bridge ADC + CAN transceiver


def gauges():
    """the 8 foil gauges on the hook's web, in the hook's frame (as hook())"""
    h, out = hook(), []
    for z in GAUGE_Z:
        bb = (h & (bd.Pos(0, FY, z) * bd.Box(200, 200, 0.5))).bounding_box()
        for x in (bb.min.X + 4.0 + GAUGE[0] / 2, bb.max.X - 4.0 - GAUGE[0] / 2):
            for y in (bb.min.Y - GAUGE[2] / 2, bb.max.Y + GAUGE[2] / 2):
                out.append(bd.Pos(x, y, z) * bd.Box(GAUGE[0], GAUGE[2], GAUGE[1]))
    return out


def gauge_node():
    """the gauge node on the hand plate's outer face, over the finger (on the L2 / R2 CAN bus)"""
    return bd.Pos(*NODE_C) * bd.Box(NODE[1], NODE[0], NODE[2])


def about_deviation(a):
    return bd.Pos(0, FY, WZ) * bd.Rot(a, 0, 0) * bd.Pos(0, -FY, -WZ)


def about_finger(a):
    return bd.Pos(0, 0, FZ) * bd.Rot(0, a, 0) * bd.Pos(0, 0, -FZ)


def about_wrist_flexion(a):
    return bd.Pos(0, 0, WZ) * bd.Rot(0, a, 0) * bd.Pos(0, 0, -WZ)


def about_roll(a):
    return bd.Pos(0, FY, 0) * bd.Rot(0, 0, a) * bd.Pos(0, -FY, 0)


def about_rotation(a):
    """the shoulder rotation joint at a degrees (about z through the arm's line)"""
    return bd.Pos(0, ABD_Y, 0) * bd.Rot(0, 0, a) * bd.Pos(0, -ABD_Y, 0)


def about_abduction(a):
    """the abduction joint at a degrees (+ = left arm out / up)"""
    return bd.Pos(0, ABD_Y, ZS) * bd.Rot(a, 0, 0) * bd.Pos(0, -ABD_Y, -ZS)


def about_flexion(a):
    """the flexion joint at a degrees (- = arm forward and up)"""
    return bd.Pos(0, 0, ZS) * bd.Rot(0, a, 0) * bd.Pos(0, 0, -ZS)


def distal(roll=0.0, wfl=0.0, wdev=0.0, finger=0.0):
    """locations of the distal frames 4 .. 8 (relative to the elbow's frame) at the given joint angles"""
    D5 = about_roll(roll)
    D6 = D5 * about_wrist_flexion(wfl)
    D7 = D6 * about_deviation(wdev)
    return {4: bd.Location(), 5: D5, 6: D6, 7: D7, 8: D7 * about_finger(finger)}


def arm_parts(latch_lift=0.0):
    """[(frame 1 .. 8, part, colour, label)], all drawn at the zero pose"""
    AL, ACT = bd.Color(0.78, 0.80, 0.83), bd.Color(0.36, 0.37, 0.40)
    W = wrist_actuators()
    out = [(f, p, c, "") for f, p, c in (
        (1, shoulder_bracket(), AL), (1, abduction_actuator(), ACT), (2, upper_arm(), AL),
        (2, rotation_actuator(), ACT), (3, humerus(), AL), (3, elbow_actuator(), ACT), (4, forearm(), AL),
        (4, roll_actuator(), ACT), (4, forearm_bearing(), ACT),
        *((4, q, AL) for q in forearm_bearing_parts().values()),
        (5, wrist_link(), AL), (5, W["wrist flexion"], ACT), (6, gimbal(), AL),
        *((f, q, ACT) for f, q in wrist_bearings().values()),
        (6, W["wrist deviation"], ACT), (7, hand(), AL), (7, finger_actuator(), ACT), (8, hook(), AL),
        *((f,q,ACT) for f,q in finger_drive_parts().values()), (8, finger_ratchet(), ACT), *((7, q, ACT) for q in finger_latch(latch_lift).values()),
        (7, gauge_node(), bd.Color(0.15, 0.50, 0.30)), *((8, g, bd.Color(0.85, 0.65, 0.10)) for g in gauges()))]
    from real import encoders as EN                                        # the AKE90-8 output encoders + node
    out += [(f, p, c, n) for n, (f, p, c) in EN.wrist().items()]
    return out


def pose(parts, flex=0.0, abd=0.0, rot=0.0, elb=0.0, roll=0.0, wfl=0.0, wdev=0.0, finger=0.0):
    """arm_parts() placed at the given joint angles (deg), chest frame"""
    T1 = about_flexion(flex)
    T2 = T1 * about_abduction(abd)
    T3 = T2 * about_rotation(rot)
    T4 = T3 * about_elbow(elb)
    D = distal(roll, wfl, wdev, finger)
    out = []
    for f, p, c, n in parts:
        q = {1: T1, 2: T2, 3: T3}[f] * p if f <= 3 else T4 * D[f] * p
        q.color = c
        if n:
            q.label = n
        out.append(q)
    return out


def arm_assembly(flex=0.0, abd=0.0, rot=0.0, elb=0.0, roll=0.0, wfl=0.0, wdev=0.0, finger=0.0, latch_lift=0.0):
    """the left arm's parts (structure + actuators, coloured) at the given joint angles (deg), chest frame"""
    return pose(arm_parts(latch_lift), flex, abd, rot, elb, roll, wfl, wdev, finger)


STRUCTURE = ("shoulder_bracket", "upper_arm", "humerus", "forearm", "wrist_link", "gimbal", "hand", "hook")


def _bb_hit(a, b):
    p, q = a.bounding_box(), b.bounding_box()
    return not (p.max.X < q.min.X or q.max.X < p.min.X or p.max.Y < q.min.Y or q.max.Y < p.min.Y or
                p.max.Z < q.min.Z or q.max.Z < p.min.Z)


def hits(moving, fixed, tol=0.5):
    out = []
    for mn, m in moving.items():
        for fn, f in fixed.items():
            if _bb_hit(m, f):
                v = getattr(m & f, "volume", 0.0)
                if v > tol:
                    out.append((mn, fn, round(v)))
    return out


if __name__ == "__main__":
    from real import torso as TO
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "STEP", "real")
    br, ab, ua, ro = shoulder_bracket(), abduction_actuator(), upper_arm(), rotation_actuator()
    fx = TO.shoulder_actuators()["L"]
    for n, p in (("shoulder bracket", br), ("upper arm", ua)):
        print("%s: valid %s, solids %d, %.0f g" % (n, p.is_valid, len(p.solids()), p.volume * AL7075))
    print("  static:", hits({"bracket": br, "upper arm": ua}, {"abduction act": ab, "flexion act": fx, "rotation act": ro})
          + hits({"upper arm": ua}, {"bracket": br}) or "clear")
    ch = TO.chest()
    body_parts = {"chest": ch, "head": TO.head_mount(), **TO.cage(), **TO.lidars(),
                  **{n: bd.Pos(*c) * bd.Box(*s) for n, (c, s, _) in TO.bay().items()}}
    # flexion -170..60 with the bracket and the abduction actuator, against the chest, its bay, lidars, head and guard
    h = []
    for a in range(-170, 61, 10):
        h += [(a,) + t for t in hits({"bracket": about_flexion(a) * br, "abduction act": about_flexion(a) * ab}, body_parts)]
    print("flexion sweep (shoulder):", h or "clear")
    # abduction -12..180 at flexion 0: the upper arm + rotation actuator against the shoulder
    h = []
    for a in list(range(-12, 181, 6)) + [180]:
        mv = {"upper arm": about_abduction(a) * ua, "rotation act": about_abduction(a) * ro}
        h += [(a,) + t for t in hits(mv, {"bracket": br, "abduction act": ab})]
    print("abduction sweep vs shoulder:", h or "clear")
    # the most inward abduction clear of the body, per flexion angle
    lim = {}
    for f in range(-170, 61, 20):
        for a in range(10, -31, -2):
            mv = {k: about_flexion(f) * about_abduction(a) * v for k, v in (("upper arm", ua), ("rotation act", ro))}
            if hits(mv, body_parts):
                lim[f] = a + 2
                break
        else:
            lim[f] = "<= -30"
    print("inward abduction limit by flexion (deg):", lim)
    hu, el = humerus(), elbow_actuator()
    print("humerus: valid %s, solids %d, %.0f g" % (hu.is_valid, len(hu.solids()), hu.volume * AL7075))
    h = []
    for a in range(-70, 91, 10):
        h += [(a,) + t for t in hits({"humerus": about_rotation(a) * hu, "elbow act": about_rotation(a) * el},
                                     {"upper arm": ua, "rotation act": ro, "bracket": br, "abduction act": ab})]
    print("rotation sweep vs upper arm / shoulder:", h or "clear")
    # the finger -90 .. 20: the hook and its ratchet against the hand, the finger drive and the latch (not the pawl:
    # drawn engaged, it rides up over each tooth as the hook closes)
    hk, rt = hook(), finger_ratchet()
    fixed = {"hand": hand(), "finger act": finger_actuator(), **{k: v for k, v in finger_latch().items() if k != "finger pawl"}}
    h = []
    for a in range(-90, 21, 2):
        h += [(a,) + t for t in hits({"hook": about_finger(a) * hk, "ratchet": about_finger(a) * rt}, fixed, tol=0.05)]
    print("finger sweep vs hand / latch:", h or "clear")
    for k, v in (("shoulder_bracket_L", br), ("upper_arm_L", ua), ("humerus_L", hu)):
        v.label, v.color = k, bd.Color(0.78, 0.80, 0.83)
        bd.export_step(v, os.path.join(out, k + ".step"))
    for a in (ab, ro, el):
        a.color = bd.Color(0.36, 0.37, 0.40)
    kids = [br, ab, ua, ro, hu, el]
    kids += [bd.mirror(k, bd.Plane.XZ) for k in kids]
    for k, c in zip(kids[6:], kids[:6]):
        k.color = c.color
    bd.export_step(bd.Compound(children=kids + TO.assembly()), os.path.join(out, "torso_shoulders.step"))
