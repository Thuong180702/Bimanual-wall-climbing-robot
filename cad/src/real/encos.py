"""ENCOS actuator bodies for the real robot. (2026-12-01) The A13720 / A10020-P2-24 / A8112 bodies are the vendor STEPs'
outer profiles (cad/vendor/encos_*.step, aifitlab; cad/tools/vendor_profile.py -> encos_profiles.json) revolved,
with the mounting holes on the faces the vendor STEPs and installation drawings put them: the A13720's front ring
is 20 mm behind its output face (the datasheet-era drawing had 3), the A8112's rear bolt face 51 (had 42).

Canonical actuator frame (as cad/src/purchased): +Z the axis, z = 0 the OUTPUT face, the
body at z < 0. Millimetres.
"""
import json, os
import math
from cadgen import build123d as bd

PROFILE = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "encos_profiles.json")))

# key: dia, length, front ring (n, M, pcd), output (pilot dia, n, M, pcd), rear (n, M, pcd),
#      finned barrel length, centre hole dia
#      stub: the rear cover behind the barrel (radius, length) -- its power + CAN sockets sit on its rim and
#      plug in from the side (ENCOS installation drawings via aifitlab, 2026-11-29: "电源和CAN接口" on the
#      rear cover's flats/notches, which are 3-18 mm inside this radius)
#      ring / back: the front ring's and the rear bolt face's z (vendor STEP); pins: output dowels (n, dia, pcd);
#      out2: a second output bolt circle (n, M, pcd)
SPEC = {
    "A13720": dict(d=170, L=84.5, front=(12, 4, 155), out=(70, 3, 5, 40), rear=(20, 4, 155), fin=50, hole=29, stub=(65, 14.5),
                   ring=-20.0, back=-70.0, out2=(3, 5, 50), pins=(3, 6, 54.4),
                   # (2026-12-01, vendor STEP) the rear face's 20 x M4 are NOT evenly spaced: none at 80/100/260/280
                   rear_a=(10, 20, 40, 50, 70, 110, 130, 140, 160, 170, 190, 200, 220, 230, 250, 290, 310, 320, 340, 350)),
    "A10020": dict(d=124, L=85.0, front=(10, 4, 116.5), out=(62, 6, 5, 50), rear=(8, 4, 116.5), fin=66, hole=8, stub=(50, 15.5),
                   ring=-3.5, back=-69.5, pins=(3, 6, 35)),
    # EC-A10020-P1-12 (forearm roll): 124 x 60, the rear cover 9.5 long with its sockets on two flats 72 apart
    "A10020s": dict(d=124, L=60.0, front=(10, 4, 116.5), out=(62, 6, 5, 50), rear=None, fin=40, hole=8, stub=(50, 9.5)),
    "A8112":  dict(d=105, L=53.0, front=(8, 4, 97), out=(54, 6, 4, 50), rear=(8, 4, 97), fin=0, hole=0, stub=(44.4, 2.0),
                   ring=-3.5, back=-51.0),
}


def _holes(n, m, pcd, z, depth, a0=0.0):
    return [bd.Pos(pcd / 2 * bd.Vector(1, 0, 0).rotate(bd.Axis.Z, a0 + 360 * i / n).X,
                   pcd / 2 * bd.Vector(1, 0, 0).rotate(bd.Axis.Z, a0 + 360 * i / n).Y, z - depth / 2)
            * bd.Cylinder(m / 2, depth) for i in range(n)]


def rear_angles(key):
    """the rear face's tapped holes, degrees in the drive frame"""
    s = SPEC[key]
    return list(s.get("rear_a") or [360.0 * i / s["rear"][0] for i in range(s["rear"][0])])


def _rear_holes(key, z, depth):
    n, m, pcd = SPEC[key]["rear"]
    return [bd.Pos(pcd / 2 * math.cos(math.radians(a)), pcd / 2 * math.sin(math.radians(a)), z - depth / 2) * bd.Cylinder(m / 2, depth)
            for a in rear_angles(key)]


def body(key):
    if key in PROFILE:
        return _vendor(key)
    s = SPEC[key]
    d, L = s["d"], s["L"]
    sr, sl = s["stub"]
    b = bd.Pos(0, 0, -(L - sl) / 2 - 1.5) * bd.Cylinder(d / 2, L - sl - 3)  # housing
    b += bd.Pos(0, 0, -1.5) * bd.Cylinder(d / 2 - 4, 3)                       # front ring step
    b += bd.Pos(0, 0, -L + sl / 2) * bd.Cylinder(sr, sl)                     # rear cover with the sockets
    b += bd.Pos(0, 0, -1.0) * bd.Cylinder(s["out"][0] / 2, 2.0)               # output pilot, flush at z = 0
    if s["fin"]:                                                              # cooling fins: grooves round the barrel
        z0, n = -(L - s["fin"]) / 2 - 3, int(s["fin"] / 5)
        for i in range(n):
            g = bd.Pos(0, 0, z0 - 5 * i - 1.25) * (bd.Cylinder(d / 2 + 1, 2.5) - bd.Cylinder(d / 2 - 3, 2.5))
            b -= g
    for h in _holes(*s["front"], z=-3, depth=6) + _holes(*s["out"][1:], z=0, depth=6):
        b -= h
    if s["rear"]:
        for h in _holes(*s["rear"], z=-L + sl + 6, depth=6):                 # on the barrel's rear face
            b -= h
    if s["hole"]:
        b -= bd.Pos(0, 0, -L / 2) * bd.Cylinder(s["hole"] / 2, L + 2)
    return b


def _vendor(key):
    """the vendor STEP's outer profile revolved, with the mounting holes (output, front ring, rear face, dowels)"""
    s = SPEC[key]
    pts = [(0.0, 0.0)]
    for z0, z1, r in PROFILE[key]:
        pts += [(r, z0), (r, z1)]
    pts.append((0.0, PROFILE[key][-1][1]))
    b = bd.revolve(bd.make_face(bd.Plane.XZ * bd.Polyline(*pts, close=True)), bd.Axis.Z)
    cuts = _holes(*s["out"][1:], z=0, depth=8) + _holes(*s["front"], z=s["ring"], depth=10) \
        + _rear_holes(key, z=s["back"] + 10, depth=10)
    if "out2" in s:
        cuts += _holes(*s["out2"], z=0, depth=8, a0=60.0)
    if "pins" in s:
        cuts += _holes(*s["pins"], z=0, depth=7)
    for h in cuts:
        b -= h
    if s["hole"]:
        b -= bd.Pos(0, 0, -s["L"] / 2) * bd.Cylinder(s["hole"] / 2, s["L"] + 2)
    return b
