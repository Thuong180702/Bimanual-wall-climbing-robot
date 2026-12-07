"""Outer radius profile r(z) of each ENCOS vendor STEP in the canonical actuator frame (+Z the axis, z 0 the output
face, body z < 0), stepped every 0.25 mm and merged -> cad/src/real/encos_profiles.json; encos.body revolves it.
    python cad/tools/vendor_profile.py"""
import json, math, os, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from cadgen import build123d as bd, read_step
V = os.path.join(ROOT, "vendor")
T = {"A13720": ("encos_ec-a13720-p1-11.4-3dmodel.step", lambda s: bd.Pos(-8.8, -10.6, -34.0) * s),
     "A10020": ("encos_ec-a10020-p2-24-3dmodel.step", lambda s: bd.Pos(0, 0, -58.0) * (bd.Rot(180, 0, 0) * s)),
     "A8112": ("encos_ec-a8112-p1-18-3dmodel.step", lambda s: bd.Pos(0, 0, -99.125) * (bd.Rot(90, 0, 0) * s))}
STEP = 0.25
TOL = 0.1                                                # a face that ends within this of a bin's edge stays out of it
out = {}
for k, (f, tr) in T.items():
    s = tr(read_step(os.path.join(V, f)))
    spans = []                                           # every face: its z span and its largest radius
    for fc in s.faces():
        bb = fc.bounding_box()
        if fc.geom_type == bd.GeomType.CYLINDER and abs(fc.axis_of_rotation.direction.Z) > 0.999 \
                and math.hypot(fc.axis_of_rotation.position.X, fc.axis_of_rotation.position.Y) < 0.1:
            r = fc.radius
        else:
            vs, _ = fc.tessellate(0.05, 0.3)
            r = max([math.hypot(v.X, v.Y) for v in vs] or [0.0])
        spans.append((bb.min.Z, bb.max.Z, r))
    zmin = min(a for a, _, _ in spans)
    n = int(math.ceil(-zmin / STEP - 1e-6))
    rb = [0.0] * n
    for a, b, r in spans:
        for i in range(max(0, int((-b + TOL) / STEP)), min(n, int(math.ceil((-a - TOL) / STEP)))):
            rb[i] = max(rb[i], r)
    k2 = 6                                               # closing over 1.5 mm: fill the fin grooves and chamfers
    rb = [max(rb[i], min(max(rb[max(0, i - k2):i + 1]), max(rb[i:i + k2 + 1]))) for i in range(n)]  # dips <= k2 bins
    steps, z0 = [], 0.0                                  # merge bins within 0.5 mm of radius
    for i in range(n):
        r = round(rb[i], 1)
        if steps and abs(steps[-1][2] - r) <= 0.5:
            steps[-1][1] = -(i + 1) * STEP
            steps[-1][2] = max(steps[-1][2], r)
        else:
            steps.append([-i * STEP, -(i + 1) * STEP, r])
    out[k] = [[round(a, 2), round(b, 2), r] for a, b, r in steps]
    print(k, "length %.1f" % -zmin, " ".join("%g..%g:r%g" % tuple(x) for x in out[k]), flush=True)
json.dump(out, open(os.path.join(ROOT, "src", "real", "encos_profiles.json"), "w"), indent=0)
