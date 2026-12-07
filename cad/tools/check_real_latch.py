"""Check nominal latch mounting, opening stops and an unloaded release path on the actual CAD.

The trajectory is a geometric witness, not a controller or a load test. Angles are degrees,
lengths mm and forces N. Run with the repository Python environment.
"""
import math
import sys
from pathlib import Path

from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from real import arm as A

bd = A.bd


def overlap(a, b):
    return getattr(a & b, "volume", 0.0)


def check():
    rt, hk, hand = A.finger_ratchet(), A.hook(), A.hand()
    latch = A.finger_latch()
    pawl, pin = latch["finger pawl"], latch["finger pawl pin"]
    spring, sol = latch["finger latch spring"], latch["finger latch solenoid"]
    assert all(p.is_valid and len(p.solids()) == 1 for p in (rt, hk, hand, *latch.values()))
    seat, outer = A.RT["y"]
    area = overlap(bd.Pos(0, -0.01, 0) * rt, hk) / 0.01
    assert area > 100 and overlap(rt, hk) < 1e-5
    for x, z in A.ratchet_screw_centres():
        assert overlap(A._ycyl(1.64, seat - 9.99, seat, x, z), hk) < 1e-5
        assert overlap(A._ycyl(2.24, seat, outer, x, z), rt) < 1e-5
        assert hk.is_inside((x, seat - 10.1, z))
    x, z = A._pol(*A.RT["dowel"], A.FZ)
    dowel = A._ycyl(1.99, outer - 30, outer, x, z)
    assert overlap(dowel, hk) + overlap(dowel, rt) < 1e-5
    assert hk.is_inside((x, seat - 7.1, z))
    retainer = latch["finger pawl retainer"]
    assert all(overlap(retainer, p) < 1e-5 for p in (hand, pin, pawl, rt, hk))
    # A seated heel bears on the hand. Lifting immediately separates it.
    assert overlap(A.about_pawl(-.10) * pawl, hand) > .1
    for other in (hk, hand, pawl, rt):
        assert overlap(pin, other) < 1e-5
    assert overlap(pawl, spring) + overlap(pawl, sol) < 1e-5
    print(f"Seating area {area:.1f} mm²; two keyed pockets, M4 screws and dowel mate.")

    stops = range(-50, 6, 5)
    for angle in stops:
        assert overlap(A.about_finger(angle) * rt, pawl) < 1e-5
        assert overlap(A.about_finger(angle + 0.5) * rt, pawl) > 0.05
    print("All 12 indexed stops contact within +0.5° of opening.")


    # Intersect the finite-width push rod and spring end-coil envelopes with the actual cam.
    rod = A._sol_x(A.SOL["rod"][0], -50, -15)
    coil = A._sol_x(A.SPRING["outer"], -50, -15) - A._sol_x(A.SPRING["inner"], -51, -14)
    seated_x = A.SOL["wall"][0] - A.SOL["stand_off"] + A.SOL["bush"][1] + A.SOL["rod"][1]
    def rod_x(a):
        return ((A.about_pawl(a) * pawl) & rod).bounding_box().min.X
    released = brentq(lambda a: rod_x(a) - seated_x, 15., 25., xtol=1e-6)
    moving = A.finger_latch(released)
    lifted = moving["finger pawl"]
    assert overlap(lifted, moving["finger latch spring"]) + overlap(lifted, moving["finger latch solenoid"]) < 1e-5
    crest_envelope = A._ycyl(A.RT["r"][1], seat, outer, 0, A.FZ)
    radial_clearance = lifted.distance_to(crest_envelope)
    assert radial_clearance > 1.0
    root, crest = A._pol(31, 129.75, A.FZ), A._pol(34, 130.05, A.FZ)
    tx, tz = (a + .30*(b-a) for a, b in zip(root, crest))
    start_angle = math.degrees(math.atan2(tz-A.FZ, tx))
    tip = bd.Vertex(tx, A.SOL["y"], tz)
    n = math.ceil(released * 2)  # at most 0.5 degree per sample
    last_x = last_energy = None
    max_force = max_close = 0.0
    for i in range(n + 1):
        angle = released * i / n
        transform = A.about_pawl(angle)
        q = transform * pawl
        assert overlap(q, hand) < 1e-5
        # Follow the pocket with the finger until the pawl clears the entire crest envelope.
        if i == 0 or q.distance_to(crest_envelope) < 0.1:
            c = (transform * tip).center()
            max_close = math.degrees(math.atan2(c.Z - A.FZ, c.X)) - start_angle
        for start in (-50, -25, 5):  # both sector ends plus a full interior tooth
            assert overlap(A.about_finger(start - max_close) * rt, q) < 1e-5
        x = (q & rod).bounding_box().min.X
        cam_x = (q & coil).bounding_box().max.X
        length = A.SOL["seat"] + 3.0 - cam_x
        compression = A.SPRING["free"] - length
        energy = 0.5 * A.SPRING["rate"] * compression**2  # N mm
        if i == 0:
            seated_force = A.SPRING["rate"] * compression
            start_x = x
        else:
            assert x > last_x
            force = (energy - last_energy) / (x - last_x)
            if force > max_force:
                max_force = force
                peak_stroke = (last_x - start_x, x - start_x)
        last_x, last_energy = x, energy
    print(f"At {A.SOL['gap']:.2f} mm stroke: {released:.2f}° pawl, {radial_clearance:.2f} mm "
          f"clear of all crests. Sampled unloaded path closes finger {max_close:.2f}°.")
    print(f"Seated spring {seated_force:.2f} N; released spring {A.SPRING['rate']*compression:.2f} N; peak spring-only push-rod "
          f"demand {max_force:.2f} N over {peak_stroke[0]:.2f}..{peak_stroke[1]:.2f} mm (interval average).")

    drive = A.finger_actuator()
    gap = min((A.about_finger(a) * rt).distance_to(hand) for a in range(-90, 21))
    assert gap >= 0.99
    for a in range(-90, 21, 2):
        T = A.about_finger(a)
        assert not A.hits({"hook": T * hk, "sector": T * rt},
                          {"hand": hand, "drive": drive, "pin": pin, "retainer": retainer, "spring": spring, "solenoid": sol}, tol=1e-4)
    print(f"Finger -90°..+20° sampled; minimum sector-to-hand gap {gap:.2f} mm.")


if __name__ == "__main__":
    check()
