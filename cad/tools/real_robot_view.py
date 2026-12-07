"""The whole real robot as drawn: legs (the right one the left mirrored), pelvis, waist, chest
with its bay, lidars, head pedestal and guard, both arms (the right one mirrored), at one pose, with the
cable harness (cad/src/real/harness.py).

    python cad/tools/real_robot_view.py out.step [stand|hang] [nocable]
    (nocable: without the harness; its routes were redrawn on the 0.85 robot 2026-12-01, for the look only)
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cadgen import build123d as bd
from real import pelvis as P, torso as TO, arm as A, harness as HN
from real_leg_view import leg, AL, ACT

POSES = {"stand": dict(flex=0, abd=8, rot=0, elb=-20),
         "hang": dict(flex=-170, abd=10, rot=0, elb=-20, wfl=0, finger=-30)}

if __name__ == "__main__":
    pose = POSES[sys.argv[2] if len(sys.argv) > 2 else "stand"]
    L = leg()
    kids = []
    for c in L.children:
        a = bd.Pos(0, P.HY, 0) * c
        a.color = c.color
        b = bd.mirror(a, bd.Plane.XZ)
        b.color = c.color
        kids += [a, b]
    for c in A.arm_assembly(**pose):
        b = bd.mirror(c, bd.Plane.XZ)
        b.color = c.color
        kids += [c, b]
    # the cables: both arms' at this pose (the right mirrored), the waist's and both legs' at zero
    cables = "nocable" not in sys.argv
    q = tuple(pose.get(k, 0) for k in ("flex", "abd", "rot", "elb", "roll", "wfl", "wdev", "finger"))
    for c in (HN.assembly(q) if cables else []):
        b = bd.mirror(c, bd.Plane.XZ)
        b.color, b.label = c.color, c.label + " R"
        kids += [c, b]
    for n, c in ({**HN.legs(), **HN.chest()} if cables else {}).items():         # legs, waist, battery, lidars
        c.color, c.label = HN.PLUG_COL if n.startswith("plug") else HN.COL, n
        kids.append(c)
    from real import encoders as EN                            # the ankle drives' output encoders, both legs
    for n, (s, col) in EN.ankle().items():
        a = bd.Pos(0, P.HY, HN.T.ZKN) * s
        b = bd.mirror(a, bd.Plane.XZ)
        a.color, a.label, b.color, b.label = col, n + " L", col, n + " R"
        kids += [a, b]
    pv, wa, wb = P.pelvis(), P.waist_actuator(), P.waist_bearing()
    pv.color, wa.color, wb.color = AL, ACT, bd.Color(0.55, 0.56, 0.58)
    bd.export_step(bd.Compound(children=kids + [pv, wa, wb] + TO.assembly()), sys.argv[1])
