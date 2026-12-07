"""Hip of the real robot, 0.85 build (2026-12-01, cad/tools/optimize_robot.py; left leg, the right its mirror).

Leg frame (mm): origin at the hip centre where the roll and pitch axes cross, x forward, y outward, z up.
The yaw axis runs 40 mm BEHIND the hip centre (XY): the roll drive sits coaxially behind the hip and a yaw axis
through the hip centre swung it into the other leg past ~15 deg toe-out; at -40 one leg turns 35 out with the
other at 0, both 16 (pelvis.py, the swept limits).

Drives (all ENCOS, 48 V):
  yaw   A8112-P1-18 over the hip (output face down at z ZY), floating in a thin four-point bearing (KD045XP0)
        whose outer ring the yaw link's cup holds (as before 2026-12-01);
  roll  A10020-P2-24 DIRECT (no linkage), on the x axis behind the hip, output forward at x XRO;
  pitch A10020-P2-24 direct, on the y axis through the hip centre, output outboard at y YP.

Every A10020 joint is one CARTRIDGE (cartridge_flange / cartridge_hub, the drive's own frame: z its axis, z 0 its
output face): the A10020 mounts only by its front ring (10 x M4 on 116.5) and its output bearing is rated 300 N.m
(aifitlab), so the fixed part bolts on the front ring as a flange that also holds a crossed-roller bearing (THK
RB7013, 70 x 100 x 13) just in front of the output, and the moving part is a hub through that bearing onto the
output (6 x M5 on 50). The bending shares between the two bearings in parallel; the drive keeps the torque.
"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cadgen import build123d as bd
from real.cnc import machined
from real.encos import body, SPEC

AL7075 = 2.81e-3      # g/mm3

# ---- layout
XY = -40.0            # yaw axis x
ZY = 110.0            # yaw output face (as before: the pelvis unchanged in z); the pitch flange sweeps to z ~91 at
                      # roll 45, under the cup's disc (z 101)
XRO = -92.5           # roll output face (faces +x); its body to x -177.5
YP = SPEC["A10020"]["L"] / 2      # 42.5: pitch output face (faces +y); its body y -42.5 .. 42.5
# the hip-yaw bearing (KD045XP0, 114.3 x 139.7 x 12.7, as 2026-11-30): inner ring on the pelvis's skirt, outer ring
# in the yaw link's cup; the drive floats on torque pins (pelvis.py)
YB = (57.15, 69.85, 12.7)             # bearing bore r, outer r, width
YB_Z0 = ZY + 4.3                      # its bottom face
CUP = (74.0, 66.0, ZY - 3.0)          # the cup: outer r, its ledge's inner r, the disc's top

# ---- the A10020 cartridge (drive frame)
CB = (35.0, 50.0, 13.0, 1.5)          # RB7013: bore r, outer r, width, its back face z
CF_T = CB[3] + CB[2] + 2.0            # 16.5: the flange's front face
CH_T = CF_T + 2.0                     # 18.5: the hub's front face (the moving part starts here)
CF_R = 70.0                           # flange outer r
FRONT = (10, 116.5)                   # front ring M4 bolts
OUT = (6, 50.0)                       # output M5 bolts


def loc(origin, z_dir, x_dir=None):
    if x_dir is None:
        x_dir = (0, 0, 1) if abs(z_dir[2]) < 0.9 else (1, 0, 0)
    return bd.Location(bd.Plane(origin=origin, x_dir=x_dir, z_dir=z_dir))


def _yz(sk, x0, t):      # sketch in (y, z) at x = x0, extruded t toward -x
    return bd.extrude(bd.Plane(origin=(x0 - t, 0, 0), x_dir=(0, 1, 0), z_dir=(1, 0, 0)) * sk, amount=t)


def _xz(sk, y0, t):      # sketch in (x, z) at y = y0, extruded t toward +y
    return bd.extrude(bd.Plane(origin=(0, y0 + t, 0), x_dir=(1, 0, 0), z_dir=(0, -1, 0)) * sk, amount=t)


def _xy(sk, z0, t):      # sketch in (x, y) at z = z0, extruded t toward +z
    return bd.extrude(bd.Plane(origin=(0, 0, z0), x_dir=(1, 0, 0), z_dir=(0, 0, 1)) * sk, amount=t)


def C(u, v, r):
    return bd.Pos(u, v) * bd.Circle(r)


def R(u0, u1, v0, v1):
    return bd.Pos((u0 + u1) / 2, (v0 + v1) / 2) * bd.Rectangle(u1 - u0, v1 - v0)


def hull(*sks):
    return bd.make_hull(sum(sks[1:], sks[0]).edges())


def _zr(r0, r1, z0, z1):
    """a ring (r0 0: a disc) on the z axis"""
    c = bd.Pos(0, 0, (z0 + z1) / 2) * bd.Cylinder(r1, z1 - z0)
    return c - bd.Pos(0, 0, (z0 + z1) / 2) * bd.Cylinder(r0, z1 - z0 + 1) if r0 else c


def _bolts(n, pcd, r, z0, z1, a0=0.0):
    out = None
    for i in range(n):
        a = math.radians(a0 + 360.0 * i / n)
        c = bd.Pos(pcd / 2 * math.cos(a), pcd / 2 * math.sin(a), (z0 + z1) / 2) * bd.Cylinder(r, z1 - z0)
        out = c if out is None else out + c
    return out


# ---- the cartridge
def cartridge_flange():
    """the fixed part's mounting ring (drive frame): a 3.5 mm boss on the front ring face (z -3.5, the vendor STEP; outside the drive's r 50 nose
    step), the bearing housing (bore r 50) in front of it to z 16.5, a ledge under the outer ring, a spiral-ring
    groove over it, the 10 x M4 counterbored from the front"""
    f = _zr(52.0, CF_R, SPEC["A10020"]["ring"], 0.0) + _zr(CB[1], CF_R, 0.0, CF_T) + _zr(CB[1] - 4.0, CB[1] + 0.1, 0.0, CB[3])
    # (2026-12-01 machinability) the spiral ring's groove 0.2 off the outer ring, a lip round the bore so 1.5 mm of
    # wall stands over the groove (was 0.4)
    g1 = CB[3] + CB[2] + 1.4
    f += _zr(CB[1], CB[1] + 4.0, CF_T, g1 + 1.5)
    f -= _zr(CB[1] - 0.2, 102.34 / 2, CB[3] + CB[2] + 0.2, g1)            # (2026-12-03) Smalley VHM-100: groove
    #                                                                      dia 102.34, width 1.12 (was dia 102.0: too shallow)
    f -= _bolts(FRONT[0], FRONT[1], 2.25, SPEC["A10020"]["ring"] - 0.5, CF_T + 0.5, 18.0)
    f -= _bolts(FRONT[0], FRONT[1], 3.75, CF_T - 4.5, CF_T + 0.5, 18.0)
    return f


def cartridge_hub():
    """(2026-12-02, the user's sign-off) the moving side's hub, a turned part of its own (drive frame): r 35 through
    the RB7013's inner ring, a shoulder UNDER it (r 39, z 0 .. 1.5) on the drive's output, its top 0.05 below the
    ring's so the plate on it (hub_seat) clamps the ring; 6 x M5 clearance (the long M5 from the plate's outer face
    clamp plate + hub to the output), 3 x 6 dowels on 35 through, the harness bore. Was one piece with the plate:
    the ring had no retention on the drive side and the M5 heads were shut in under the plate."""
    top = CB[3] + CB[2] - 0.05
    h = _zr(0, CB[0], 0.0, top) + _zr(0, CB[0] + 4.0, 0.0, CB[3])
    h -= _bolts(OUT[0], OUT[1], 2.75, -0.5, top + 0.5)
    h -= _bolts(3, 35.0, 3.0, -0.5, top + 0.5)
    h -= _zr(0, 12.0, -1.0, top + 1.0)
    return h


def hub_seat(L, z_out):
    """the plate side of a cartridge, placed by L (drive frame): (boss to add: r 40 down onto the inner ring, z
    CB[3] + CB[2] .. CH_T; cuts: the 6 x M5 through boss and plate to its outer face z_out, their counterbores 5.5
    deep there (and clear beyond), the 3 dowel holes 6 deep)"""
    z0 = CB[3] + CB[2]
    boss = L * _zr(0, CB[0] + 5.0, z0, CH_T)
    cut = L * (_bolts(OUT[0], OUT[1], 2.75, z0 - 0.5, z_out + 0.5) + _bolts(OUT[0], OUT[1], 4.5, z_out - 5.5, z_out + 40.0)
               + _bolts(3, 35.0, 3.0, z0 - 0.5, z0 + 6.0) + _zr(0, 12.0, z0 - 1.0, z_out + 1.0))
    return boss, cut


def cartridge_bearing():
    """RB7013 (drive frame), for the mass list and the views"""
    return _zr(CB[0], CB[1], CB[3], CB[3] + CB[2])


# ---- placements
ROLL = loc((XRO, 0, 0), (1, 0, 0), (0, 0, 1))
PITCH = loc((0, YP, 0), (0, 1, 0), (1, 0, 0))
YAW = loc((XY, 0, ZY), (0, 0, -1), (1, 0, 0))


def actuators():
    """the module's actuators placed in the leg frame (zero pose)"""
    return {"yaw A8112": YAW * body("A8112"), "roll A10020": ROLL * body("A10020"), "pitch A10020": PITCH * body("A10020")}


def bearings():
    return {"roll RB7013": ROLL * cartridge_bearing(), "pitch RB7013": PITCH * cartridge_bearing()}


# ---- yaw link (7075): the yaw cup over the hip, a deep channel back over the roll drive and a sleeve round the
# drive's front half on which the roll flange sits (FEA 2026-12-01: the leg's ~0.9 kN.m pitch-plane moment reaches
# the flange as a couple across the bearing; a bare ring passes it on in out-of-plane bending: 348 MPa)
YL_Y = 35.0           # the channel's half width
YL_X = (XRO - 3.0, XRO + CF_T)        # the flange's x span (-95.5 .. -76)
SLV = (64.5, 75.0, XRO - 55.0)        # sleeve over the roll drive's barrel (r 62): inner r, outer r, rear end x


@machined(check_intersections=True)
def yaw_link():
    # the yaw hub under the output and the bearing cup (as 2026-11-30, about the yaw axis)
    zt = YB_Z0 + YB[2] + 3.5                                            # 1.6 mm over the spiral ring's groove
    cup = _zr(36.0, CUP[0], ZY - 9.0, CUP[2]) + _zr(0, 36.0, ZY - 9.0, ZY) \
        + _zr(YB[1], CUP[0], CUP[2], zt) + _zr(CUP[1], YB[1] + 0.5, CUP[2], YB_Z0)
    # (2026-12-03) Smalley VH-550 (5.500 in bore): groove 1.70 wide to dia 143.21 (was 1.2 to 142.5); the cup 0.5 taller
    cup -= _zr(YB[1] - 1.0, 143.21 / 2, YB_Z0 + YB[2] + 0.2, YB_Z0 + YB[2] + 1.9)
    cup = bd.Pos(XY, 0, 0) * cup
    # the channel: from under the cup back to the sleeve's rear end, down onto the sleeve (the yoke sweeps r 75 round
    # the roll axis in front of x -76: the channel keeps behind it there, or above z 90)
    side = hull(R(SLV[2], XY + 10, ZY - 24, ZY - 9), R(SLV[2], YL_X[1] - 1, SLV[1] - 8, ZY - 9))
    web = _xz(side, -YL_Y, 2 * YL_Y)
    web -= _xz(bd.offset(side, -10) - R(-200, 0, SLV[1] - 20, SLV[1] + 2), -YL_Y + 10, 2 * YL_Y - 20)   # two 10 mm walls
    # A dorsal land bridges the yoke relief into the underside of the cup.
    web += _xz(hull(R(SLV[2] + 5, XY, ZY - 15, ZY - 8), R(SLV[2] + 18, XY - 3, ZY - 8, ZY - 2)), -YL_Y, 2 * YL_Y)
    sleeve = ROLL * _zr(SLV[0], SLV[1], SLV[2] - XRO, -3.0)
    flange = ROLL * cartridge_flange()
    part = cup + web + sleeve + flange
    part -= ROLL * _zr(0, CB[1], 0.0, CF_T + 1)                         # the bearing's room
    part -= ROLL * _zr(0, 58.4, -3.5, 0.0)                              # the drive's step
    part -= ROLL * _zr(0, SLV[0], SLV[2] - XRO - 1, -3.0)               # the drive's barrel (r 62) inside the sleeve
    part -= ROLL * _bolts(FRONT[0], FRONT[1], 3.75, CF_T - 4.5, CF_T + 30, 18.0)   # screwdriver access
    # Front of the channel clears the roll yoke through its entire roll arc.
    cut_start = XRO + CH_T - 1.5
    part -= bd.Pos((cut_start + 15) / 2, 0, 0) * bd.Rot(0, 90, 0) * bd.Cylinder(91, 15 - cut_start)
    # the sleeve windowed for the drive's fins (four, between the channel and the bottom), its rear rim kept
    wl = (XRO - 3.0 - SLV[2]) - 16.0
    for a in (-30.0, -90.0, -150.0, 150.0):
        part -= bd.Rot(a, 0, 0) * bd.Pos((SLV[2] + XRO - 3) / 2, (SLV[0] + SLV[1]) / 2, 0) * bd.Box(wl, 20, 40)   # through the bore (12 left slivers)
    part -= bd.Pos(XY, 0, ZY - 1) * bd.Cylinder(54 / 2 + 0.05, 2.1)      # yaw output pilot
    for i in range(6):                                                  # 6 x M4 on 50 into the yaw output
        a = math.radians(60 * i)
        part -= bd.Pos(XY + 25 * math.cos(a), 25 * math.sin(a), ZY - 5) * bd.Cylinder(2.25, 12)
        part -= bd.Pos(XY + 25 * math.cos(a), 25 * math.sin(a), ZY - 16) * bd.Cylinder(4.0, 14)
    part -= bd.Pos(XY, 0, ZY - 5) * bd.Cylinder(12, 12)                 # harness down the yaw axis
    return part


# ---- roll yoke (7075): the roll hub, a cross plate behind the pitch drive, the side web to the pitch flange
XP = (XRO + CH_T, XRO + CH_T + 10.0)  # cross plate x -74 .. -64 (the pitch drive's barrel reaches -62)
YW = (YP, YP + CF_T)                  # side web y 42.5 .. 59 = the pitch flange's slab
ZW = 46.0                             # the cross plate / web half height


@machined
def roll_yoke():
    boss, seat = hub_seat(ROLL, XP[1] - XRO)                            # the roll hub is its own part (cartridge_hub)
    cross = _yz(hull(C(0, 0, CB[0] + 6), R(-28, YW[1], -ZW, ZW)), XP[1], XP[1] - XP[0])
    sweb = _xz(hull(C(0, 0, CF_R), R(XP[0], XP[0] + 12, -ZW, ZW)), YW[0], YW[1] - YW[0])
    sweb -= _xz(C(0, 0, CB[1]), YW[0] - 1, CF_T + 2)
    flange = PITCH * cartridge_flange()
    part = boss + cross + sweb + flange
    part -= PITCH * _zr(0, CB[1], 0.0, CF_T + 1)
    part -= PITCH * _zr(0, 58.4, -3.5, 0.0)
    part -= PITCH * _bolts(FRONT[0], FRONT[1], 3.75, CF_T - 4.5, CF_T + 30, 18.0)
    part -= _xz(C(0, 0, 63.0), YW[0] - 3.5, 3.5)                        # clear of the barrel behind the boss
    # lightening: the web pocketed from outside inside 8 mm rims, the cross plate windowed beside the hub
    part -= _xz(hull(C(-12, 0, 8), R(XP[0] + 20, XP[0] + 26, -ZW + 12, ZW - 12)) - C(0, 0, CF_R + 8), YW[1] - 6, 7)
    part -= ROLL * _zr(0, 12.0, -1.0, CH_T + 11)                        # harness through the hub
    part -= seat
    return part


# ---- the swept limits (pelvis.py checks them against the other leg)
YAW_OUT_ONE, YAW_OUT_BOTH = 35.0, 16.0


if __name__ == "__main__":
    for n, f in (("yaw link", yaw_link), ("roll yoke", roll_yoke)):
        p = f()
        print("%-10s valid %s solids %d  %.0f g" % (n, p.is_valid, len(p.solids()), p.volume * AL7075))
    a = actuators()
    yl, yk = yaw_link(), roll_yoke()
    for n, s in a.items():
        print("  yaw link vs %-12s %.1f mm3   yoke vs it %.1f mm3" % (n, (yl & s).volume, (yk & s).volume))
    print("  yaw link vs yoke %.1f mm3" % (yl & yk).volume)
