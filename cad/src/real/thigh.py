"""Thigh and knee of the real robot, 0.85 build (2026-12-01; left leg).

Thigh frame = the leg frame of hip.py at hip pitch 0 (mm): origin at the hip centre, x forward, y outward, z up;
the knee axis (y) at z ZKN.

The thigh (7075) is a box beam between the two drives: its OUTBOARD plate carries the hub on the hip-pitch output
(through the roll yoke's RB7013), its INBOARD plate the knee drive's flange. The knee is driven DIRECTLY by an ENCOS
A10020-P2-24 on the knee axis (no four-bar), output facing inboard; the calf hangs on its hub (hip.cartridge_*,
RB7013 in the thigh's flange), inboard of the thigh, so the knee folds to 125 deg past the thigh.
"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cadgen import build123d as bd
from real.cnc import machined
from real.encos import body, SPEC
from real.hip import (C, R, hull, _xz, AL7075, loc, cartridge_flange, cartridge_hub, cartridge_bearing, hub_seat, _zr, _bolts,
                      YP, CB, CF_T, CH_T, CF_R, FRONT, PITCH)

ZKN = -300.0                              # knee axis (thigh 300, calf 320: the calf's two ankle drives need the
                                          # length, toe-up -50 swings the foot into the lower one on a 289 calf)
KNEE = loc((0, -YP, ZKN), (0, -1, 0), (1, 0, 0))    # knee drive: output face y -42.5 (faces -y)
YO = (YP + CH_T, YP + CH_T + 11.5)         # outboard plate y 61 .. 72.5
YI = (-YP - CF_T, -YP - CF_T + 10.0)      # inboard plate y -59 .. -49 (the knee flange's slab)
BX = (-28.0, 36.0)                        # box x (the back face keeps 8 mm off the yaw link's roll flange at pitch 30)
BZ = (-84.0, ZKN + 66.0)                  # box z: under the pitch drive's 62 mm barrel, over the knee drive's
WT = 5.0                                  # front and rear box walls, mm
# the knee's outboard support (2026-12-01; FEA: a calf hung on the drive's side only bent 25 mm): a stub on the
# outboard plate, coaxial with the knee, in a 6905 (25 x 42 x 12) in the calf's outboard cheek
KS = (12.5, 46.0, 58.0, 17.0)             # stub r, the bearing's y span, the shoulder r (y 58 .. 61)


def actuator():
    return KNEE * body("A10020")


def bearing():
    return KNEE * cartridge_bearing()


@machined
def thigh():
    # outboard plate: the pitch hub's disc down to the box
    op = _xz(hull(C(0, 0, CB[0] + 10), R(BX[0], BX[1], BZ[1], BZ[0] + 20), C(0, ZKN, 30)), YO[0], YO[1] - YO[0])
    stub = bd.Pos(0, (KS[1] - 1.0 + YO[0]) / 2, ZKN) * bd.Rot(90, 0, 0) * bd.Cylinder(KS[0], YO[0] - KS[1] + 1.0)
    stub += bd.Pos(0, (KS[2] + YO[0]) / 2 + 0.25, ZKN) * bd.Rot(90, 0, 0) * bd.Cylinder(KS[3], YO[0] - KS[2] + 0.5)
    # inboard plate: the box's inboard wall down onto the knee flange's ring
    ip = _xz(hull(R(BX[0], BX[1], BZ[1] - 10, BZ[0]), C(0, ZKN, CF_R)), YI[0], YI[1] - YI[0])
    # the box's front / back walls and two diaphragms
    walls = sum((_xz(R(x0, x1, BZ[1] - 6, BZ[0]), YI[1] - 1, YO[0] - YI[1] + 2) for x0, x1 in
                 ((BX[0], BX[0] + WT), (BX[1] - WT, BX[1]))), bd.Part())
    dia = sum((_xz(R(BX[0], BX[1], z - 3, z + 3), YI[1] - 1, YO[0] - YI[1] + 2) for z in (BZ[0] + 3, BZ[1] + 3)), bd.Part())
    boss, seat = hub_seat(PITCH, CH_T + 8.0)                            # retain the previous bolt-head seating plane
    flange = KNEE * cartridge_flange()
    part = op + ip + walls + dia + boss + flange + stub
    part -= KNEE * _zr(0, CB[1], 0.0, CF_T + 1)                        # the knee bearing's room
    part -= KNEE * _zr(0, 58.4, -3.5, 0.0)                             # the drive's step
    part -= KNEE * _bolts(FRONT[0], FRONT[1], 3.75, CF_T - 4.5, CF_T + 30, 18.0)

    # Retain a full-depth upper root. Pocket only the lower outboard web.
    pocket = hull(C(3, -134, 21), C(3, -250, 21))
    part -= _xz(pocket, YO[1] - 5, 6)
    part -= _xz(hull(C(4, BZ[1] + 40, 14), C(4, BZ[0] - 30, 14)), YI[0] - 1, 12)
    part -= PITCH * _zr(0, 12.0, -1.0, CH_T + 12)                       # harness through the pitch hub
    part -= seat
    return part


def about_y(a, z0=0.0):
    """a rotation of a deg about the y axis through (0, 0, z0) (knee: z0 = ZKN)"""
    return bd.Pos(0, 0, z0) * bd.Rot(0, a, 0) * bd.Pos(0, 0, -z0)


if __name__ == "__main__":
    from real import hip as H
    t = thigh()
    print("thigh valid %s solids %d %.0f g" % (t.is_valid, len(t.solids()), t.volume * AL7075))
    for n, a in {**H.actuators(), "knee": actuator()}.items():
        print("  thigh vs %-12s %.1f mm3" % (n, (t & a).volume))
    yk, yl = H.roll_yoke(), H.yaw_link()
    for p in range(-110, 31, 10):
        m = about_y(p) * t
        a, b = (m & yk).volume, (m & yl).volume
        if a > 0.5 or b > 0.5:
            print("  pitch %4d: vs yoke %.0f, vs yaw link %.0f" % (p, a, b))
