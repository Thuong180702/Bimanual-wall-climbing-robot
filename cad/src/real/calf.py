"""Calf, ankle drive and foot of the real robot (left leg).

Calf frame (mm): origin on the knee axis, x forward, y outward, z up, at knee 0 the same
axes as the thigh; the ankle (cross of the pitch and roll axes) at z = -340, the sole 60 mm
under it, the foot from 70 behind to 150 ahead of the ankle.

Two CubeMars AKE90-8 high on the calf drive the ankle through two rods (G1 / KAIST): the
upper one's crank outboard, the lower one's inboard; pitch = both rods together, roll =
against each other. Each crank (37 mm) stands square to its rod at neutral and the foot pins sit
26 mm under the ankle axis, so both see ~1.46 there (was 40 mm / 1.35). The actuators sit
35 mm ahead of the leg line: at knee 135 the thigh's knee actuator swings down behind the
calf and passes the upper one with 5 mm to spare.
"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cadgen import build123d as bd
from real.cnc import machined
from cadgen import read_step
from real.hip import C, R, hull, _xz, AL7075, loc, cartridge_hub, hub_seat, YP, CB, CH_T

AK = (0.0, -320.0)                       # ankle centre (x, z): 2026-12-01 build, was -340 (289 put the lower
                                         # drive's body 7 mm over the ankle: toe-up swung the foot into it)
PITCH_RANGE = (-50, 22)                  # degrees; full roll travel with margin to the rod/crank toggle
ROLL_RANGE = (-14, 14)
ROD_FORCE_LIMIT = 4600.0                 # N per rod, actuator-generated quasi-static axial load
CRANK_TORQUE_LIMIT = 170.0               # N.m catalogue peak at each AKE90-8 output
JOINT_TORQUE_LIMIT = {"ankle_pitch": 75.0, "ankle_roll": 40.0}  # N.m, simultaneous both signs (check_real_ankle)
SOLE = AK[1] - 60.0                      # the ankle 60 over the sole, as before (the cross, cups and yoke unchanged)
# upper / lower ankle actuator axes (x, z): the upper's body (r 53.75) passes the knee drive (r 62, thigh) at 125 mm
# from the knee with >= 9 mm; the lower 108 under it (their bodies overlap in y: they may not overlap in z)
MU, ML = (35.0, -120.0), (35.0, -228.0)
YOU, YOL = 30.0, -30.0                   # their output faces (upper outward, lower inward)
PL = 6.0                                 # calf side plates, on the actuators' 82 mm rings
RC = 37.0                                # crank (was 40: 1.35 -> 1.46 at neutral, the user's call 2026-11-26 for the
                                         # 101 kg robot; 22 / 1.46 = 15.1 rad/s against the 15 running needs)
YROD, YFOOT = 53.0, 53.0                 # rod-end planes at the cranks / the foot pins (+- y). (2026-11-30 build audit:
                                         # were 49 / 50: the 10 mm rod ran 1 mm into the crank's arm, |y| <= 45, and
                                         # cut 5-370 mm3 of it over most of the range; now a 12 mm rod, 47..59)
# (2026-11-30 build audit) the ankle cranks' support. CubeMars publishes no output-bearing rating for the AKE90-8
# (a distributor quotes ~50 kg radial); the rod pulls 4.6 kN at neutral on the crank pin ~23 mm off the output face. Each crank
# is now a fork: the rod end (SI 10 E, 9 wide ball) on a 10 mm pin in double shear between the inner arm (|y|
# 37..45) and an outer arm (61.5..67.5), the arms tied by a bridge 32 mm from the pin at -90 deg (the rod runs at
# +29..180 deg from the arm, never there), the outer arm's stub (20) in a 6004 in a 12 mm plate (|y| 69.5..81.5) on
# three posts bolted (M5 + nut) to the calf plate. The rod is straddled: the drive's bearing ~44 %, the 6004 ~56 %
# (2.0 and 2.6 kN at neutral; the upper rod reaches 9.3 kN off neutral at peak torque).
ARM_O = (61.5, 67.5)                     # outer arm |y| (the rod, 47..59 at the crank, tilts 1.5 mm at roll 14)
AS_Y = (69.5, 81.5)                      # support plate |y|
AS_BRG = (21.0, 10.0, 12.0)              # 6004: outer r, stub r, width
AS_POSTS = {"U": ((270.0, 46.0), (300.0, 47.0), (330.0, 48.0)), "L": ((262.0, 46.0), (290.0, 50.0), (318.0, 46.0))}   # (deg from
# +x toward +z, r) round the drive's axis: clear of the pin + rod end (U 62..235 deg) and the bridge (U 21..194), and
# 13+ mm from the drive's ring bolts (8 on 73.5 at 22.5 + 45 k)
BRIDGE_A, BRIDGE_D = -90.0, 32.0
VENDOR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "vendor", "cubemars_ake90_8_kv35.step")


def ake90(origin, z_dir):
    s = bd.Pos(0, 0, -11.0) * (bd.Rot(-90, 0, 0) * read_step(VENDOR))      # canonical frame (purchased/ake90_8.py)
    return bd.Location(bd.Plane(origin=origin, x_dir=(1, 0, 0), z_dir=z_dir)) * s


def ake90_env(origin, z_dir):
    """clean solid envelope of the AKE90-8 (the vendor file is not a closed solid, so booleans on
    it are unreliable): output disc 53 (1 mm proud), ring 82 to -10.5, body 107.5 to -43.5,
    driver board 105.5 to -54.5 (estimate, motors.py)"""
    s = (bd.Pos(0, 0, -0.5) * bd.Cylinder(26.5, 1) + bd.Pos(0, 0, -5.75) * bd.Cylinder(41, 9.5) +
         bd.Pos(0, 0, -27) * bd.Cylinder(53.75, 33) + bd.Pos(0, 0, -49) * bd.Cylinder(52.75, 11))
    return bd.Location(bd.Plane(origin=origin, x_dir=(1, 0, 0), z_dir=z_dir)) * s


def actuators(vendor=False):
    f = ake90 if vendor else ake90_env
    return {"ankle U AKE90-8": f((MU[0], YOU, MU[1]), (0, 1, 0)),
            "ankle L AKE90-8": f((ML[0], YOL, ML[1]), (0, -1, 0))}


def _crank_perp(M, B):
    """crank pin on circle (M, RC) where the crank stands square to the rod to B (behind M)"""
    mx, mz = (M[0] + B[0]) / 2, (M[1] + B[1]) / 2
    rr = math.dist(M, B) / 2
    d = math.dist(M, (mx, mz))
    a = (RC ** 2 - rr ** 2 + d ** 2) / (2 * d)
    h = math.sqrt(max(RC ** 2 - a ** 2, 0))
    ex, ez = (mx - M[0]) / d, (mz - M[1]) / d
    px, pz = M[0] + a * ex, M[1] + a * ez
    return min([(px - h * ez, pz + h * ex), (px + h * ez, pz - h * ex)], key=lambda q: q[0])


# foot pins 26 mm UNDER the ankle axis (pins above it swing into the calf plates at +-30 roll),
# placed (searched) where each rod gives 1.35 with its crank square to it at neutral
B_U0, B_L0 = (-62.0, AK[1] - 26.0), (-74.0, AK[1] - 26.0)
A_U0, A_L0 = _crank_perp(MU, B_U0), _crank_perp(ML, B_L0)
PINS = {"U": (MU, YROD, A_U0, (B_U0[0], YFOOT, B_U0[1])), "L": (ML, -YROD, A_L0, (B_L0[0], -YFOOT, B_L0[1]))}
LROD = {k: math.dist((a[0], y, a[1]), b) for k, (m, y, a, b) in PINS.items()}


def foot_pose(p, r):
    """ankle pitch p (deg, + toe down), roll r (deg, + sole turned out) -> the foot's placement"""
    return bd.Pos(AK[0], 0, AK[1]) * bd.Rot(0, p, 0) * bd.Rot(r, 0, 0) * bd.Pos(-AK[0], 0, -AK[1])


def _foot_point(P, p, r):
    # Same roll-then-pitch placement as foot_pose, evaluated without CAD solids.
    pitch, roll = math.radians(p), math.radians(r)
    x, y, z = P[0] - AK[0], P[1], P[2] - AK[1]
    yr = y * math.cos(roll) - z * math.sin(roll)
    zr = y * math.sin(roll) + z * math.cos(roll)
    return (AK[0] + x * math.cos(pitch) + zr * math.sin(pitch), yr,
            AK[1] - x * math.sin(pitch) + zr * math.cos(pitch))


def ankle_cranks(p, r, steps=20):
    """Crank angles (deg about +y from neutral) and pins, following the assembled branch."""
    if steps < 1:
        raise ValueError("ankle continuation needs at least one step")
    out = {}
    for k, (M, y, A0, B0) in PINS.items():
        # The signed side of the M->B line identifies the assembly at neutral.
        # It stays fixed until the two circle intersections merge at a toggle.
        cross = (B0[0] - M[0]) * (A0[1] - M[1]) - (B0[2] - M[1]) * (A0[0] - M[0])
        for i in range(1, steps + 1):
            pi, ri = p * i / steps, r * i / steps
            B = _foot_point(B0, pi, ri)
            rho2 = LROD[k] ** 2 - (B[1] - y) ** 2
            dx, dz = B[0] - M[0], B[2] - M[1]
            d = math.hypot(dx, dz)
            rho = math.sqrt(max(rho2, 0.0))
            if rho2 <= 0 or not abs(RC - rho) < d < RC + rho:
                raise ValueError(f"ankle rod {k} cannot close away from a toggle at pitch {pi:g}, roll {ri:g} deg")
            a = (RC ** 2 - rho2 + d ** 2) / (2 * d)
            h = math.copysign(math.sqrt(max(RC ** 2 - a ** 2, 0.0)), cross)
            ex, ez = dx / d, dz / d
            A = (M[0] + a * ex - h * ez, M[1] + a * ez + h * ex)
        ang = math.degrees(math.atan2(A[0] - M[0], A[1] - M[1]) - math.atan2(A0[0] - M[0], A0[1] - M[1]))
        out[k] = ((ang + 180) % 360 - 180, (A[0], y, A[1]), B)
    return out


def ankle_moment_arms(p, cranks):
    """Signed pitch, roll and crank moment arms (m) for +1 N along each crank-to-foot rod."""
    pitch = math.radians(p)
    arms = {}
    for k, (_, A, B) in cranks.items():
        M, _, _, _ = PINS[k]
        ux, uy, uz = ((b - a) / LROD[k] for a, b in zip(A, B))
        x, y, z = B[0] - AK[0], B[1], B[2] - AK[1]
        # Roll axis in the calf frame is the pitch rotation applied to +X.
        roll = math.cos(pitch) * (y * uz - z * uy) - math.sin(pitch) * (x * uy - y * ux)
        crank = (A[2] - M[1]) * ux - (A[0] - M[0]) * uz
        arms[k] = ((z * ux - x * uz) / 1000, roll / 1000, crank / 1000)
    return arms


def crank_torque_limits(p, r):
    """Allowable motor output |torque| in N.m at this left/mirrored-right pose."""
    if not (PITCH_RANGE[0] <= p <= PITCH_RANGE[1] and ROLL_RANGE[0] <= r <= ROLL_RANGE[1]):
        raise ValueError("ankle command outside screened pitch/roll limits")
    arms = ankle_moment_arms(p, ankle_cranks(p, r, steps=1))
    return {k: min(CRANK_TORQUE_LIMIT, ROD_FORCE_LIMIT * abs(crank)) for k, (_, _, crank) in arms.items()}


def _ycyl(x, z, r, y0, y1):
    return bd.Pos(x, (y0 + y1) / 2, z) * bd.Rot(90, 0, 0) * bd.Cylinder(r, abs(y1 - y0))


def _ring(n, pcd, x, z, r, y0, y1, a0=0.0):
    cut = None
    for i in range(n):
        a = math.radians(a0 + 360.0 * i / n)
        c = _ycyl(x + pcd / 2 * math.cos(a), z + pcd / 2 * math.sin(a), r, y0, y1)
        cut = c if cut is None else cut + c
    return cut


# ---- the calf as 4 bolted parts (2026-11-30, the user's call: no block milled hollow, no small pieces)
#   outboard plate: 6 mm, on the upper ankle drive's ring, the 6002's collar milled on (from 9 mm plate), a hole
#       the knee block's hub passes through (a locating fit: it takes the plate's share of the knee torque)
#   inboard plate: 6 mm, on the lower drive's ring, up to the knee block's lower neck in front of the knee
#   knee block: the hub on the knee shaft (keyed, collars on the 6908s' inner races) and the neck under it,
#       between the plates; each plate 3 x M5 + dowels 6 (2 outboard, 1 inboard) into it
#   rear ties: two tube spacers (12 / 6.4) on M6 through-bolts (was a 7 mm web: the lower drive's body is
#       1.25 mm in front of it, so no thicker spacer fits there)


# ---- the calf (0.85 build, 2026-12-01): the knee is the knee drive's cartridge hub (hip.py) INBOARD of the thigh
KNEE_C = loc((0, -YP, 0), (0, -1, 0), (1, 0, 0))   # the knee drive in the calf frame (output face y -42.5, faces -y)
KP = (-YP - CH_T - 10.0, -YP - CH_T)               # knee plate y -71 .. -61, on the hub's face
SP = (-45.0, -23.0)                                # rear web x (the drives' bodies reach x -18.75)
JZ = (-180.0, -104.0)                              # the jog web z: its top folds 10 mm behind the thigh's inboard
                                                   # plate at knee 125 (at -88 it met it), behind the upper ankle drive
TIES = ((-34.0, -112.0), (-34.0, -205.0), (-30.0, -268.0))   # rear tube spacers between the plates (x, z): 12 / 6.4 on M6


@machined
def calf_parts():
    """{name: solid}, calf frame. INNER (one 7075 part): the knee hub (inboard of the thigh), the knee plate down
    behind the upper ankle drive, a jog web across to the inboard plate (y -71 .. -29) and the inboard plate on the
    lower drive's ring down to the ankle. OUTBOARD plate on the upper drive's ring down to the ankle; three rear
    tube spacers on M6 through-bolts and the ankle cross's pins tie the two"""
    from real import encoders as EN
    yo0, yo1 = YOU - 1, YOU - 1 + PL                  # outboard plate y 29 .. 35, on the upper actuator's ring
    yi0, yi1 = YOL + 1 - PL, YOL + 1                  # inboard plate y -35 .. -29, on the lower one's
    hub, seat = hub_seat(KNEE_C, -KP[0] - YP)                         # the knee hub is its own part (below)
    kp = _xz(hull(C(0, 0, CB[0] + 8), R(SP[0], SP[1], JZ[0], JZ[1])), KP[0], KP[1] - KP[0])
    jog = _xz(R(SP[0], SP[1], JZ[0], JZ[1]), KP[1] - 1, yi0 - KP[1] + 2)
    inn = _xz(hull(R(SP[0], SP[1], JZ[0], JZ[1]), C(*ML, 57), C(*AK, 24), C(-30, -268, 10)), yi0, PL)
    inn = bd.fillet(inn.edges(), 2) + _ycyl(*AK, CUP[0] + 3.5, yi1 - 1, -AB[0])
    inner = hub + bd.fillet(kp.edges().filter_by(bd.Axis.Y), 6) + jog + inn
    inner -= _xz(R(SP[0] - 1, SP[1] - 6, JZ[0] + 6, JZ[1] - 6), KP[1] + 6, yi0 - KP[1] - 12)   # the jog web hollowed between its walls,
    # open to the back (2026-12-02: closed on every side it was a sealed void no tool reaches)
    out = _xz(hull(R(SP[0], SP[1], JZ[0], JZ[1]), C(*MU, 54), C(*AK, 24), C(-30, -268, 10)), yo0, PL)
    out = bd.fillet(out.edges(), 2) + _ycyl(*AK, CUP[0] + 3.5, AB[0], yo0 + 1)
    # (2026-12-01) the outboard cheek on the thigh's knee stub (a 6905 in it, y 46 .. 58) and a jog block down to the
    # plate behind the upper drive: the calf straddles the knee drive (FEA: hung on one side it bent 25 mm)
    from real.thigh import KS
    ck = (KS[1] - 1.0, KS[2] + 1.0)
    # its arm runs straight down the front of the block: folded to 125 the arm's back edge stays behind the thigh's box
    cheek = _xz(hull(C(0, 0, 30), R(-32.0, SP[1], JZ[1], -76)), ck[0], ck[1] - ck[0])
    jogo = _xz(R(SP[0], SP[1], JZ[1] - 20, -76), yo1 - 1, ck[1] - yo1 + 1)
    out += bd.fillet(cheek.edges().filter_by(bd.Axis.Y), 5) + jogo
    # (2026-12-02) the upper crank's arm tip reaches r 60 of its axis: swung to -52..-56 deg (ankle pitch -50..-10) it
    # ran 1 mm into the jog block's front face; the block and cheek are cleared to r 62 round the crank in its y span
    out -= _ycyl(*MU, 62.0, yo1 + 0.5, ARM_O[1] + 1.0)
    out -= _ycyl(0, 0, 21.0, ck[0] - 1, ck[1] + 1)                                     # the 6905's housing
    out += _ycyl(0, 0, 21.0, ck[1] - 1.0, ck[1]) - _ycyl(0, 0, 18.0, ck[1] - 1.5, ck[1] + 0.5)   # a lip over its outer ring
    out -= _ycyl(*MU, 28, yo0 - 1, yo1 + 1) + _ring(8, 73.5, *MU, 2.25, yo0 - 1, yo1 + 1, 22.5)
    inner -= _ycyl(*ML, 28, yi0 - 1, yi1 + 1) + _ring(8, 73.5, *ML, 2.25, yi0 - 1, yi1 + 1, 22.5)
    out -= _ycyl(*AK, CUP[0], AB[0] - 1, AB[1] + 1)
    inner -= _ycyl(*AK, CUP[0], -AB[1] - 1, -AB[0] + 1)
    out -= _xz(hull(C(26, -205, 12), C(38, -262, 14), C(8, -268, 9)), yo0 - 1, PL + 2)     # opened over the lower drive's back
    inner -= seat
    P = {"calf inner": inner, "calf outboard plate": out, "cartridge hub": KNEE_C * cartridge_hub()}
    for i, (x, z) in enumerate(TIES):
        P["calf rear tie %d" % (i + 1)] = _ycyl(x, z, 6.0, yi1, yo0) - _ycyl(x, z, 3.2, yi1 - 1, yo0 + 1)
        P["calf outboard plate"] -= _ycyl(x, z, 3.3, yo0 - 1, yo1 + 1)
        P["calf inner"] -= _ycyl(x, z, 3.3, yi0 - 1, yi1 + 1)
    for side, key in (("U", "calf outboard plate"), ("L", "calf inner")):              # the ankle supports' M5
        M = PINS[side][0]
        y0, y1 = (yo0, yo1) if side == "U" else (yi0, yi1)
        for a, r in AS_POSTS[side]:
            P[key] -= _ycyl(M[0] + r * math.cos(math.radians(a)), M[1] + r * math.sin(math.radians(a)), 2.75, y0 - 1, y1 + 1)
    return P


def calf():
    """the bolted calf as one shape (masses, clearances); its parts: calf_parts()"""
    return bd.Compound(list(calf_parts().values()))


def _bridge(side):
    M, _, A, _ = PINS[side]
    a = math.atan2(A[1] - M[1], A[0] - M[0]) + math.radians(BRIDGE_A)
    return (A[0] + BRIDGE_D * math.cos(a), A[1] + BRIDGE_D * math.sin(a))


@machined
def crank(side):
    """drawn at neutral; spigot through the plate on the 53 mm output (6 x M5 on 40), arm outside it; (2026-11-30) a
    fork: outer arm, bridge, the stub into the support's 6004"""
    M, y, A, _ = PINS[side]
    sg = 1 if side == "U" else -1
    yo = YOU if side == "U" else YOL
    y_sp = (yo, yo + sg * (PL + 1))
    y_arm = (yo + sg * (PL + 1), yo + sg * (PL + 9))
    Q = _bridge(side)
    sp = _ycyl(*M, 26, *sorted(y_sp))
    arm = _xz(hull(C(*M, 33), C(*A, 13), C(*Q, 10)), min(y_arm), 8)  # hub r 33 (was 24): it carries the encoder ring
    oy = sorted((sg * ARM_O[0], sg * ARM_O[1]))
    out = _xz(hull(C(*M, 28), C(*A, 13), C(*Q, 10)), oy[0], oy[1] - oy[0])   # r 28 (was 22): room for the access holes
    br = _ycyl(*Q, 10, *sorted((sg * (abs(yo) + PL + 8.5), sg * (ARM_O[0] + 0.5))))
    p = sp + bd.fillet(arm.edges(), 2) + bd.fillet(out.edges(), 1.5) + br
    p += _ycyl(*M, AS_BRG[1], *sorted((sg * (ARM_O[1] - 0.5), sg * AS_Y[1])))        # the stub into the 6004
    if side == "U":                                    # (2026-12-02) its end carries the encoder ring (MRA022, 8 H6) on a Ø8 r6 spigot
        p += _ycyl(*M, AS_BRG[1], AS_Y[1] - 0.1, AS_Y[1] + 0.5) + _ycyl(*M, 4.0, AS_Y[1] + 0.4, AS_Y[1] + 0.5 + 5.3)
    ys = y_sp + y_arm                                                                # (2026-12-02: for L, min(y_sp)/max(y_arm) was a 2 mm
    p -= _ring(6, 40, *M, 2.75, min(ys) - 1, max(ys) + 1)                           # stub and the six holes came out sealed)
    p -= _ycyl(*A, 5, min(y_arm) - 1, max(y_arm) + 1) + _ycyl(*A, 5, oy[0] - 1, oy[1] + 1)
    p -= _ring(6, 40, *M, 5.0, oy[0] - 1, oy[1] + 1)                                # (2026-12-02) 10 mm holes on the six M5: the
                                                                                   # screws and the key go through the outer arm
    return p


@machined
def ankle_support(side):
    """the crank's outer support plate (7075, on the calf plate by three posts): a 6004 round the crank's stub"""
    M = PINS[side][0]
    sg = 1 if side == "U" else -1
    yo = YOU if side == "U" else YOL
    pts = [(M[0] + r * math.cos(math.radians(a)), M[1] + r * math.sin(math.radians(a))) for a, r in AS_POSTS[side]]
    sk = hull(C(*M, AS_BRG[0] + 5), *[C(*q, 8) for q in pts])
    py = sorted((sg * AS_Y[0], sg * AS_Y[1]))
    p = bd.fillet(_xz(sk, py[0], py[1] - py[0]).edges(), 1.5)
    y_plate = abs(yo) + PL - 1                                                      # the calf plate's outer face (|y| 34 .. 35)
    for q in pts:
        p += _ycyl(*q, 6.0, *sorted((sg * y_plate, sg * (AS_Y[0] + 0.5))))
    pk = bd.offset(sk, -5) - C(*M, AS_BRG[0] + 7)
    for q in pts:
        pk -= C(*q, 12) + hull(C(*M, 4), C(*q, 4))
    try:
        p -= _xz(pk, *((py[1] - 8, 9) if sg > 0 else (py[0] - 1, 9)))
    except Exception:                      # noqa: BLE001 -- unpocketed rather than no part
        pass
    p -= _ycyl(*M, AS_BRG[0], py[0] - 1, py[1] + 1)
    if side == "U":                                                                # the crank encoder's cap
        from real import encoders as EN
        p -= EN.cap_holes(*EN.ANK_U[1:], flange=EN.CAP_CRANK)
    for q in pts:
        p -= _ycyl(*q, 2.75, *sorted((sg * y_plate, sg * (AS_Y[1] + 1))))             # M5 through, nut inside the calf plate
        p -= _ycyl(*q, 4.5, *sorted((sg * (AS_Y[1] - 5), sg * (AS_Y[1] + 1))))         # head counterbore
    return p


# the foot's rod end (2026-12-02): Aurora / Timken MW-M10, female M10 right hand, 28 deg on a shoulder bolt (vendor page):
# head D 27, head width H 10.5, ball 19.05 x W 14, shank K 19, base to centre A 43
FOOT_RE = (13.5, 10.5, 9.525, 14.0, 9.5, 43.0)   # head r, housing width, ball r, ball width, shank r, base to centre


def rod(A, B, shaft_only=False):
    """bought ends on a turned rod: a rod end SIL 10 E (female M10 LEFT hand, ball 9 wide, housing 29 x 7) on the crank's pin;
    at the foot a HIGH-MISALIGNMENT rod end (female M10, >= +-20 deg; 2026-11-30 build audit: the DIN 71802 ball
    socket it replaces is a snap-on joint, Ganter's size 16 holds 80 N pull-off, against the rod's 4.6 kN), on an
    M10 shoulder bolt + spacer into the foot's boss along y (MW-M10, right hand); between them a 12 mm steel rod with M10
    ends, left hand at the crank (the length set by turning it)"""
    v = bd.Vector(*A) - bd.Vector(*B)
    L = v.length
    shaft = bd.Solid.make_cylinder(6, L - 29, bd.Plane(origin=bd.Vector(*B) + v.normalized() * FOOT_RE[0], z_dir=v.normalized()))
    u = v.normalized()                                                # the foot end's shank, head to its base
    shank = bd.Solid.make_cylinder(FOOT_RE[4], FOOT_RE[5] - FOOT_RE[0] + 1, bd.Plane(origin=bd.Vector(*B) + u * (FOOT_RE[0] - 1), z_dir=u))
    if shaft_only:
        return shaft + shank
    eye = bd.Pos(*A) * bd.Rot(90, 0, 0) * (bd.Cylinder(14.5, 7) + bd.Cylinder(8.5, 9))
    eye -= bd.Pos(*A) * bd.Rot(90, 0, 0) * bd.Cylinder(5, 10)
    fe = bd.Pos(*B) * bd.Rot(90, 0, 0) * (bd.Cylinder(FOOT_RE[0], FOOT_RE[1]) + bd.Cylinder(FOOT_RE[2], FOOT_RE[3]))
    fe -= bd.Pos(*B) * bd.Rot(90, 0, 0) * bd.Cylinder(5, FOOT_RE[3] + 2)
    return eye + fe + shank + shaft


# ankle bearings (2026-11-30): drawn-cup needle bearings with a closed end (INA BK, as a cardan joint's cups),
# pressed in from outside over the cross's pins; the pins' tips on the cups' closed ends locate the cross. Pitch
# BK1512 (15 x 21 x 12, C0r 9.4 kN: 3.3 x the 6002's 2.85) at |y| 23..35, half in a collar inside the plate (a
# cup or circlip past 35 meets the upper rod at pitch -50 / roll -20); roll BK1212 (12 x 18 x 12) in the yoke's
# cheeks at |x| 20..32. The pins run on the cups' needles: the cross is hardened (58 HRC), pins ground h6.
# The cross goes in pushed to one side (its pins pass the empty bores), then the cups are pressed on.
AB = (23.0, 35.0)                        # pitch cups' inner / outer face (|y|): the outer is the plate's
RB = (20.0, 32.0)                        # roll cups' inner / outer face (|x|): the yoke's cheeks
CUP = (10.5, 9.0)                        # bores for the pitch (21) and roll (18) cups


@machined
def cross():
    """the ankle cross (steel, one piece): pitch trunnions (y) in the calf, roll trunnions (x) in the foot"""
    c = bd.Pos(AK[0], 0, AK[1]) * bd.Box(36, 36, 28)
    c = bd.fillet(c.edges().filter_by(bd.Axis.Z), 8)                                  # a journal cross's round body
    c = bd.chamfer(c.edges().filter_by(bd.Plane.XY), 2)                               # (2026-11-30 audit: was a cube)
    # (2026-12-02, fix6) the rear roll pin (-x) runs in an OPEN cup (HK1212) and carries the roll encoder's ring
    # (MRA022HP008, 8 H6 bore) on a Ø8 r6 spigot past it; the front closed cup stops the cross one way, a DIN 471
    # circlip + a 0.5 mm thrust washer against the rear cheek the other. The pitch pins keep their closed cups.
    c += _ycyl(*AK, 7.5, -AB[1] + 1, AB[1] - 1)                                       # pitch pins 15, tips on the cups' ends
    xc = lambda r, x0, x1: bd.Pos((x0 + x1) / 2, 0, AK[1]) * bd.Rot(0, 90, 0) * bd.Cylinder(r, x1 - x0)
    c += xc(6, -RB[1] - 0.5, RB[1] - 1) + xc(4.0, -RB[1] - 0.5 - 5.3, -RB[1] - 0.4)  # roll pins 12, the rear one's spigot
    c -= xc(6.1, -RB[0] + 0.5, -RB[0] + 1.6) - xc(5.75, -RB[0] + 0.4, -RB[0] + 1.7)              # DIN 471-12 groove (rear)
    return c


STUD = (22.0, 16.0, 15.0)                # ball centre to the stud's seat face, the boss's depth (y), the M10's depth


@machined
def foot():
    """one body: a 14 mm sole (pocketed underneath, ribbed) in a rounded foot outline (~260 x 132), a raised heel that carries
    the two ball studs' bosses, the roll-bearing saddle on top; under the ankle the top stays at
    -384 so the calf's ankle bosses (bottom -366) clear it"""
    bu, bl = PINS["U"][3], PINS["L"][3]
    outline = hull(C(bu[0], bu[1], 19), C(bl[0], bl[1], 19), C(-70, 0, 24), C(96, 36, 28), C(96, -36, 28), C(120, 0, 26))   # 2026-12-01: toe 22 mm shorter (~238 long)
    base = bd.extrude(bd.Plane.XY.offset(SOLE) * outline, amount=14)
    base = bd.fillet(base.edges().group_by(bd.Axis.Z)[-1], 6)                         # rounded top rim
    # underside pockets (a rubber sole goes over them): 4 mm skin, ribs along and across
    pocket = bd.extrude(bd.Plane.XY.offset(SOLE - 1) * bd.offset(outline, -7), amount=11)
    for rib in (bd.Pos(30, 0, SOLE + 4) * bd.Box(300, 8, 12),) + tuple(bd.Pos(x, 0, SOLE + 4) * bd.Box(8, 200, 12) for x in (-40, 20, 80)):
        pocket -= rib
    # an 8 mm frame under the ankle yoke (FEA: the toe load bends it here; its middle saw 22-25 MPa and was
    # pocketed 2026-11-26, the long and cross ribs run through it)
    pocket -= bd.Pos(20, 0, SOLE + 4) * (bd.Box(128, 60, 12) - bd.Box(112, 44, 12))   # its ends are the x -40 / 80 ribs
    base -= pocket
    # a keel on top from the yoke to the toe: the sole works as a T beam under the toe load
    keel = bd.extrude(bd.Plane(origin=(0, 8, 0), x_dir=(1, 0, 0), z_dir=(0, -1, 0)) *
                      bd.Polygon((20, SOLE + 10), (110, SOLE + 10), (40, SOLE + 34), (20, SOLE + 34), align=None), amount=16, dir=(0, -1, 0))
    heel = bd.extrude(bd.Plane.XY.offset(SOLE + 10) * hull(C(bu[0], bu[1], 15), C(bl[0], bl[1], 15), C(-36, 0, 24)), amount=16)
    heel = bd.chamfer(heel.edges().group_by(bd.Axis.Z)[-1], 1)          # (2026-12-01) was R6: the rod-end grooves feathered it
    # (2026-11-30) the rods' ball joints are bought (DIN 71802 CS16, angled): each ball stud (M10) screws into a
    # boss inboard of its ball along y, the stud's axis the joint's free one (ankle pitch turns the socket
    # round it); the foot's roll tilts the stud out of square with the rod by (roll - 0.6) deg, so the ankle roll is
    # held to +-14 (2026-11-30) against the CS form's 15 deg cone (a +-30 roll needed 28.5: no stud direction helps)
    studs = None
    for B in (bu, bl):
        sg = 1 if B[1] > 0 else -1
        y0 = sg * (abs(B[1]) - STUD[0])                                                 # the stud's seat face
        b = _xz(hull(C(B[0], B[2], 11), R(B[0] - 11, B[0] + 11, SOLE + 10, B[2])), min(y0, y0 - sg * STUD[1]), STUD[1])
        b = bd.fillet(b.edges(), 2) - _ycyl(B[0], B[2], 4.25, y0 - sg * (STUD[1] + 1), y0 + sg)   # tapped M10, through (blind it left a 1 mm floor)
        studs = b if studs is None else studs + b
    saddle = _ankle_yoke()
    p = base + heel + studs + saddle + keel
    xc = lambda r, x0, x1: bd.Pos((x0 + x1) / 2, 0, AK[1]) * bd.Rot(0, 90, 0) * bd.Cylinder(r, abs(x1 - x0))
    p -= xc(CUP[1], -RB[1] - 1, RB[1] + 1)                                              # roll cups BK1212 front / HK1212 rear (18 OD)
    from real import encoders as EN                                                     # (2026-12-02) the roll encoder's cap
    # the rear cheek's face carries the roll encoder's cap (r 22): a pad round the roll axis (the teardrop is r 20)
    p += xc(22.5, -RB[1], -RB[0] - 2.0) - xc(CUP[1], -RB[1] - 1, -RB[0] + 1)
    p -= EN.cap_holes(*EN.ANK_R[1:])
    # (2026-11-30 build audit) a groove in the heel's top under each rod end: its head (r 15.5) turns round the pin
    # with the ankle pitch and sat 7.5 mm into the heel (the old ball socket, r 12, 4 mm)
    for B in (bu, bl):
        sg = 1 if B[1] > 0 else -1
        ys = sorted((sg * (abs(B[1]) - STUD[0]), sg * (abs(B[1]) + FOOT_RE[1] / 2 + 14)))
        # (2026-12-03) a flat-bottomed slot (bottom = the old round groove's, walls on its diameter): the heel's side
        # (12.9 mm off the rod's axis) cut the round groove's lower half at 41 deg -- a knife edge along it
        rr = FOOT_RE[0] + 3.0                                           # from the stud's seat (1 mm wall left before)
        p -= bd.Pos(B[0] - 20.0, (ys[0] + ys[1]) / 2, B[2] - rr + 30.0) * bd.Box(2 * rr + 40.0, ys[1] - ys[0], 60.0)   # open to the back: the heel's slanted side met its rear wall at ~30 deg
    return p


def _ankle_yoke():
    """one U-shaped yoke for the roll bearings: its y-z section is a teardrop (20 mm round over
    a 26 mm neck), so rolling +-30 deg about x it stays clear of the calf's ankle bosses; the cradle
    between the cheeks leaves the cross its +-30 deg"""
    sk = hull(C(0, AK[1], 20), C(0, AK[1] - 32, 13)) + R(-13, 13, SOLE + 10, AK[1] - 32)   # narrow down to the sole: a flare there rolls up into the bosses
    blk = bd.extrude(bd.Plane(origin=(-32, 0, 0), x_dir=(0, 1, 0), z_dir=(1, 0, 0)) * sk, amount=64)
    cradle = bd.Pos(AK[0], 0, AK[1] + 20) * bd.Box(2 * RB[0], 60, 40) + bd.Pos(AK[0], 0, AK[1]) * bd.Rot(0, 90, 0) * bd.Cylinder(24, 2 * RB[0])
    y = blk - cradle
    try:
        return bd.fillet(y.edges(), 2.5)
    except Exception:                      # noqa: BLE001 -- keep the sharp yoke rather than fail
        return y


if __name__ == "__main__":
    from real import thigh as T
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "STEP", "real")
    cf, cU, cL, cx, ft = calf(), crank("U"), crank("L"), cross(), foot()
    acts = actuators()
    for n, p in (("calf_L", cf), ("ankle_crank_U_L", cU), ("ankle_crank_L_L", cL), ("ankle_cross_L", cx), ("foot_L", ft)):
        print("%s: valid %s, %.0f g" % (n, p.is_valid, p.volume * AL7075))
    for n, a in acts.items():
        print("  calf vs %s: %.1f mm3" % (n, (cf & a).volume))
    print("rods %.1f / %.1f mm; pins U %s %s, L %s %s" % (LROD["U"], LROD["L"], [round(v, 1) for v in A_U0], [round(v, 1) for v in B_U0],
          [round(v, 1) for v in A_L0], [round(v, 1) for v in B_L0]))
    # pitch ratio per rod and the crank swings over the ankle range
    for p_, r_ in [(0, 0)] + [(p, r) for p in PITCH_RANGE for r in ROLL_RANGE]:
        cr = ankle_cranks(p_, r_)
        print("  ankle pitch %4d roll %4d: crank U %6.1f, L %6.1f deg" % (p_, r_, cr["U"][0], cr["L"][0]))
    d = ankle_cranks(0.5, 0)
    print("  pitch ratio at neutral: U %.2f  L %.2f" % (d["U"][0] / 0.5, d["L"][0] / 0.5))
    hits = []
    from real import encoders as EN                                    # (2026-12-02) the encoder caps on the cross's pins
    fixed = {"calf": cf, **acts, "crank U encoder cap": EN.cap(*EN.ANK_U[1:], flange=EN.CAP_CRANK)}
    rcap = EN.cap(*EN.ANK_R[1:])
    for p_ in sorted({*range(*PITCH_RANGE, 10), PITCH_RANGE[1]}):
        for r_ in (-14, -7, 0, 7, 14):                       # the ankle roll range (2026-11-30 ruling)
            cr = ankle_cranks(p_, r_)
            mv = {"foot": foot_pose(p_, r_) * ft, "rod U": rod(cr["U"][1], cr["U"][2]), "rod L": rod(cr["L"][1], cr["L"][2]),
                  "crank U": bd.Pos(MU[0], 0, MU[1]) * bd.Rot(0, cr["U"][0], 0) * bd.Pos(-MU[0], 0, -MU[1]) * cU,
                  "crank L": bd.Pos(ML[0], 0, ML[1]) * bd.Rot(0, cr["L"][0], 0) * bd.Pos(-ML[0], 0, -ML[1]) * cL,
                  "roll encoder cap": foot_pose(p_, r_) * rcap}
            for a, o in mv.items():
                for b, f in fixed.items():
                    if (a, b) in (("crank U", "ankle U AKE90-8"), ("crank L", "ankle L AKE90-8")):
                        continue
                    v = getattr(o & f, "volume", 0.0)
                    if v > 0.5:
                        hits.append((p_, r_, a, b, round(v)))
            sh = {"rod U": rod(cr["U"][1], cr["U"][2], True), "rod L": rod(cr["L"][1], cr["L"][2], True)}
            for a, b in (("rod U", "foot"), ("rod L", "foot"), ("rod U", "crank L"), ("rod L", "crank U")):
                v = getattr(sh[a] & mv[b], "volume", 0.0)   # the rod's shaft (its ends sit on the studs by design)
                if v > 0.5:
                    hits.append((p_, r_, a + " shaft", b, round(v)))
    print("ankle sweep:", hits[:20] or "clear", len(hits))
    # the knee range 0..125: the thigh (with its knee drive) against the calf assembly at neutral ankle
    th, km = T.thigh(), T.actuator()
    sup = {"support " + k: ankle_support(k) for k in "UL"}
    hits = []
    for k in range(0, 126, 5):
        to_calf = bd.Rot(0, -k, 0) * bd.Pos(0, 0, -T.ZKN)          # thigh frame -> calf frame at knee k
        calf_side = {"calf": cf, **acts, "crank U": cU, "crank L": cL, "foot": ft, **sup, "crank U encoder cap": EN.cap(*EN.ANK_U[1:], flange=EN.CAP_CRANK)}
        for a, o in (("thigh", th), ("knee act", km)):
            for b, f in calf_side.items():
                v = ((to_calf * o) & f).volume
                if v > 0.5:
                    hits.append((k, a, b, round(v)))
    print("knee sweep:", hits[:20] or "clear", len(hits))
