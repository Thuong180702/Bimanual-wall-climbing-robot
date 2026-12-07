"""Measure the elbow rear screws and the three arm encoder interfaces in CAD."""
import math
import sys
from pathlib import Path

from OCP.BRepAdaptor import BRepAdaptor_Surface

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cad/src"))
from real import arm as A, encoders as E

bd = A.bd


def check_elbow():
    vendor = bd.import_step(ROOT / "cad/vendor/myactuator_rmd_x15_450.step")
    bores = []
    for face in vendor.faces():
        if face.geom_type != bd.GeomType.CYLINDER:
            continue
        cyl = BRepAdaptor_Surface(face.wrapped).Cylinder()
        p = cyl.Location()
        if abs(cyl.Radius() - 2.1) < .001 and abs(math.hypot(p.X(), p.Z()) - 78.5) < .001:
            bb = face.bounding_box()
            if abs(bb.min.Y - 26.0) < .001:
                bores.append((math.degrees(math.atan2(p.Z(), p.X())) % 360, bb.max.Y - bb.min.Y))
    assert len(bores) == 12
    body = A.humerus()
    seat = A.EY + A.X15_L + 16.0
    face = seat - 16.0
    for (angle, depth), clock in zip(sorted(bores), range(15, 360, 30)):
        assert abs(angle - 8.0 - clock) < .01
        assert depth - 6 > 2.7
        x, z = A._pol(78.5, clock, A.ELB_Z)
        shank = A._ycyl(2.5, face, seat, x, z)
        head_and_tool = A._ycyl(4.75, seat, seat + 50, x, z)
        assert A.hits({"plate": body}, {"shank": shank, "insertion": head_and_tool}, tol=1e-5) == []
        assert body.is_inside((x + 3.6, seat - .1, z))
    print(f"X15 rear: 12 M5x22; 16 mm grip; 6 mm entry; minimum drilled depth {min(d for _, d in bores):.3f} mm. "
          "All head and straight axial insertion envelopes Ø9.5 x 50 clear.")


def check_encoders():
    for spec, phase, carrier in ((E.ROLL, 0, A.forearm), (E.WFL, .5, A.gimbal), (E.WDEV, 0, A.hand)):
        kit, origin, normal, centre = spec
        carrier = carrier()
        transform = E._loc(origin, normal, centre)
        count, r, pilot = E.KIT[kit]["ring_scr"]
        assert abs(2 * pilot - 2.05) < .001
        for i in range(count):
            a = 2 * math.pi * (i + phase) / count
            axis = bd.Pos(r * math.cos(a), r * math.sin(a), -2.75)
            pin = transform * axis * bd.Cylinder(pilot - .005, 5.5)
            assert not A.hits({"drill": pin}, {"carrier": carrier}, tol=1e-6)
            # The carrier supplies material on both radial sides of the bore mouth.
            for offset in (-1.4, 1.4):
                point = transform * bd.Vertex((r + offset) * math.cos(a), (r + offset) * math.sin(a), -.4)
                assert carrier.is_inside(point.center()), (kit, i, offset)
        gap = E.head(*spec).distance_to(E.ring(*spec))
        assert abs(gap - .2) < .001
        print(f"{kit}, axis {normal}: 8 x Ø2.05 on PCD {2*r:g}, ring-to-head {gap:.3f} mm.")


if __name__ == "__main__":
    check_elbow()
    check_encoders()
