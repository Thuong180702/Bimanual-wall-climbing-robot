"""Peak-load stress of the real robot's structural parts (voxel FEA, real_fea.py).

Loads use the mass of the generated real robot, three body weights on one leg
and two body weights shared between the shoulders for the two-hand hang.
Each part: supports where it is bolted to the part before it, loads where the next one bolts
on (see CASES). Criterion (2026-11-26, the common one for legged robots): these loads are rare
peaks (all actuators at peak with 3 x weight at once), so the surface stress = element-centre
von Mises (99.5th percentile away from the loaded / fixed nodes) x 1.4 (voxel centres sit inside
the surface fibre) <= 0.52 x yield = 260 MPa; the running stride's loads (~0.6 of these) then
sit at <= 156 MPa, under 7075-T6's ~160 MPa fatigue strength at 5e8 cycles.

    python cad/tools/real_stress.py [part ...]
"""
import functools, json, math, os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from real_fea import Model, voxelize
from real.hip import AL7075

FACTOR, ALLOW = 1.4, 260.0
PITCH = {"chest": 2.5, "chest one-hand catch": 2.5}            # the chest is big (1.8 mm: 51 MPa, 2.5: 54, 3.0: 40)


def ring(c, axis, r0, r1, lo, hi):
    """nodes within radius r0..r1 of the axis line through c, axial coordinate lo..hi"""
    ax = "xyz".index(axis)
    def f(P):
        q = P - np.asarray(c, float)
        rad = np.sqrt((q ** 2).sum(1) - q[:, ax] ** 2)
        return (rad >= r0) & (rad <= r1) & (P[:, ax] >= lo) & (P[:, ax] <= hi)
    f.regions = [dict(axis=ax, centre=list(c), inner=r0, outer=r1, low=lo, high=hi)]
    return f


def union_regions(*regions):
    def contains(points):
        return np.logical_or.reduce([region(points) for region in regions])
    contains.regions = [entry for region in regions for entry in region.regions]
    return contains


def cases(design_mass_kg=None):
    from real import hip as H, thigh as T, calf as K, pelvis as P, torso as TO
    out = {}
    from real.hip import CB, CF_T, CH_T, CF_R, XRO, YP, XY, YB, YB_Z0, CUP
    model = Path(__file__).resolve().parents[2] / "urdf/real/_actuators.json"
    minimum_mass = math.ceil(json.loads(model.read_text())["total_mass"])
    if design_mass_kg is not None and design_mass_kg < minimum_mass:
        raise ValueError(f"Design mass must cover the generated robot ({minimum_mass} kg)")
    weight = (minimum_mass if design_mass_kg is None else design_mass_kg) * 9.81
    G = 3 * weight * np.array([0.30, 640 / 3000, 1.0])
    HANG = max(1080.0, weight)  # keep the existing two-hand proof-load floor
    ANKLE_ROD = K.ROD_FORCE_LIMIT  # axial-force design bound under the coupled motor derating
    T330 = 330e3
    foot = np.array([0.0, 0.0, T.ZKN + K.AK[1] - 60.0])            # the sole under the hip (leg frame)
    # thigh: fixed on its pitch hub; the knee flange takes the calf (GRF + its moment about the flange) and the knee
    # drive's torque reaction
    # (the calf straddles the knee drive: half the leg on the drive's flange, half on the outboard stub)
    kc = np.array([0.0, 0.0, T.ZKN])
    Mk = np.cross(foot - kc, G) / 2
    out["thigh"] = (T.thigh, ring((0, 0, 0), "y", 0, CB[0], YP, YP + CH_T),
                    [(ring((0, 0, T.ZKN), "y", CB[1], CF_R, -YP - CF_T, -YP), G / 2, Mk + [0, T330, 0]),
                     (ring((0, 0, T.ZKN), "y", 0, T.KS[0] + 0.5, T.KS[1], T.KS[2]), G / 2, Mk)])
    # calf (inner + outboard plate): fixed on the knee hub; the ankle bosses take the foot (GRF + both rods), each
    # ankle drive's ring its rod's pull and its torque
    out["calf"] = (K.calf, lambda Pn: ring((0, 0, 0), "y", 0, CB[0], -YP - CH_T, -YP)(Pn) | ring((0, 0, 0), "y", 20.5, 23, T.KS[1], T.KS[2])(Pn),
                   [(ring((0, 0, K.AK[1]), "y", 10.5, 24, -40, 40), G + [0, 0, 2 * ANKLE_ROD], (0, 0, 0)),
                    (ring((K.MU[0], 0, K.MU[1]), "y", 30, 42, K.YOU - 1.5, K.YOU + 2), (0, 0, -ANKLE_ROD), (0, 170e3, 0)),
                    (ring((K.ML[0], 0, K.ML[1]), "y", 30, 42, K.YOL - 2, K.YOL + 1.5), (0, 0, -ANKLE_ROD), (0, 170e3, 0))])
    # foot: fixed in the roll cups; ground at the toe, both rods pulling the heel pins
    bu, bl = K.PINS["U"][3], K.PINS["L"][3]
    out["foot"] = (K.foot, ring((0, 0, K.AK[1]), "x", 8.5, 14, -33, 33),
                   [(lambda P: (P[:, 0] > 80) & (P[:, 2] < K.SOLE + 1), (0, 0, G[2]), (0, 0, 0)),
                    (ring((bu[0], bu[1], bu[2]), "y", 4.5, 12, bu[1] - 25, bu[1] + 25), (0, 0, -ANKLE_ROD), (0, 0, 0)),
                    (ring((bl[0], bl[1], bl[2]), "y", 4.5, 12, bl[1] - 25, bl[1] + 25), (0, 0, -ANKLE_ROD), (0, 0, 0))])
    # hip-yaw link: held by the yaw bearing's outer ring in its cup and the yaw output's hub; the roll flange takes
    # the leg (GRF + its moment) and the roll drive's torque
    rf = np.array([XRO - 3 + CF_T / 2, 0.0, 0.0])
    out["hip yaw link"] = (H.yaw_link, union_regions(ring((XY, 0, 0), "z", YB[1] - 0.5, CUP[0], YB_Z0, YB_Z0 + YB[2]),
                             ring((XY, 0, 0), "z", 0, 30, H.ZY - 9.5, H.ZY + 0.5)),
                           [(ring((0, 0, 0), "x", CB[1], CF_R, XRO - 3, XRO + CF_T), G, np.cross(foot - rf, G) + [T330, 0, 0])])
    # roll yoke: fixed on the roll hub; the pitch flange takes the leg and the pitch drive's torque
    pf = np.array([0.0, YP + CF_T / 2, 0.0])
    out["roll yoke"] = (H.roll_yoke, ring((0, 0, 0), "x", 0, CB[0], XRO, XRO + CH_T),
                        [(ring((0, 0, 0), "y", CB[1], CF_R, YP - 3, YP + CF_T), G, np.cross(foot - pf, G) + [0, T330, 0])])
    # pelvis: fixed in the waist bearing's seat; one leg's yaw socket brings its stance
    def bonded_pelvis():
        # The installed torque pins have clearance in slots and no support or applied
        # load in this deck case. Leaving them floating makes the stiffness singular.
        plates = [part for name, part in P.pelvis_parts().items() if "torque pins" not in name]
        bonded = functools.reduce(lambda a, b: a + b, plates)
        if len(bonded.solids()) != 1:
            raise ValueError("The bolted pelvis load path must be one connected solid")
        return bonded
    out["pelvis"] = (bonded_pelvis, ring((0, 0, 0), "z", 58, 61, P.BR[2], P.BR[3]),
                     [(ring((XY, P.HY, 0), "z", 53.5, 62, P.ZD0 - 0.5, P.ZD0 + 3), G, (330e3, 330e3, 90e3))])   # the socket's flange (2026-12-01)
    # chest: held by the waist bearing's outer race in the waist ring (r 75: weight and tilt; 2026-12-23, it was held
    # over the whole floor out to r 84, which hid the floor), the waist drive's peak (90 N.m) on its boss; hanging,
    # each shoulder pulls up with its flexion actuator's reaction torque, into the 20 mm ring on the drive's front
    # ring (2026-12-01, vendor STEP). One-hand catch: 3 x weight up on the left shoulder alone
    race = ring((0, 0, 0), "z", 73.0, 77.0, P.BR[2] - 0.5, P.BR[3] + 0.5)
    shoulder = lambda sg: ring((0, sg * (TO.SY - 20), TO.ZS), "y", 72, 84, *sorted((sg * (TO.SY - 20.5), sg * (TO.SY - 17))))
    waist = (ring((0, 0, 0), "z", 20, 32, TO.ZW - 0.5, TO.ZW + 3), (0, 0, 0), (0, 0, 90e3))
    pack = (lambda Pn: (Pn[:, 0] < -TO.XD + 1) & (np.abs(np.abs(Pn[:, 1]) - 70) < 6), (0, 0, -180), (0, 0, 0))
    out["chest"] = (TO.chest, race, [(shoulder(1), (0, 0, HANG), (0, 400e3, 0)), (shoulder(-1), (0, 0, HANG), (0, 400e3, 0)), pack, waist])
    out["chest one-hand catch"] = (TO.chest, race, [(shoulder(1), (0, 0, 3 * weight), (0, 400e3, 0)), pack, waist])
    # shoulder bracket: fixed on the flexion output; the abduction actuator's front ring brings the
    # hang (0.93 kN), the abduction peak (400 N.m) and the flexion peak passed on to the arm (330 N.m)
    from real import arm as A
    out["shoulder bracket"] = (A.shoulder_bracket, ring((0, TO.SY, TO.ZS), "y", 0, 30.5, TO.SY - 0.5, TO.SY + 1),
                               [(ring((A.XO, A.ABD_Y, TO.ZS), "x", 72.5, 85, A.XO + 11.5, A.XO + 13.5), (300, 0, HANG), (450e3, 400e3, 0))])
    # upper arm: fixed on the abduction output (its hub face); the rotation actuator's rear ring brings
    # the hang (0.93 kN) and, all at once, the abduction, flexion and rotation peaks (400, 330, 400 N.m)
    out["upper arm"] = (A.upper_arm, ring((A.XO, A.ABD_Y, TO.ZS), "x", 0, 57, A.XO - 1.5, A.XO + 0.5),
                        [(ring((0, A.ABD_Y, 0), "z", 70, 85, A.CAP0 - 0.5, A.CAP0 + 2), (300, 0, -HANG), (450e3, 400e3, 400e3))])
    # humerus (layout C): fixed on the rotation output; the elbow X15's rear face (its 12 x M5 on 157) brings the hang
    # and the elbow, rotation and abduction peaks into the outboard plate
    out["humerus"] = (A.humerus, ring((0, A.ABD_Y, 0), "z", 0, 34, A.ROT_Z - 1.5, A.ROT_Z + 0.5),
                      [(ring((0, 0, A.ELB_Z), "y", 66, 85, A.EY + A.X15_L - 0.5, A.EY + A.X15_L + 1.5), (300, 0, -HANG), (450e3, 450e3, 400e3))])
    # forearm (2026-12-01): fixed on the elbow output (its hub face); the forearm bearing's seat on the sleeve brings
    # the hang with the elbow peak (450) and a sideways 200 N.m, the inner flange under the drive's shoulder the roll's 120
    out["forearm"] = (A.forearm, ring((0, 0, A.ELB_Z), "y", 0, 57, A.EY - 1.5, A.EY + 0.5),
                      [(ring((0, A.FY, 0), "z", A.AK80[0], A.FB[0] + 4.5, A.FR_Z, A.FB_Z0 + A.FB[2]), (300, 0, -HANG), (200e3, 450e3, 0)),
                       (ring((0, A.FY, 0), "z", 41, A.AK80[0] + 1, A.FR_Z + 0.5, A.FR_Z + 8.5), (0, 0, 0), (0, 0, 120e3))])
    # wrist link (2026-11-30): held by the forearm bearing's outer ring in its cup and the roll output's hub; the
    # flexion bearing's cup (RB5013) brings the hang and the wrist peaks (170 each) with the roll's 150
    out["wrist link"] = (A.wrist_link, lambda Pn: ring((0, A.FY, 0), "z", A.FB[1] - 0.5, A.FB_CUP[0], A.FB_Z0, A.FB_Z0 + A.FB[2])(Pn)
                         | ring((0, A.FY, 0), "z", 0, 30, A.FR_Z - 1.5, A.FR_Z + 0.5)(Pn),
                         [(ring((0, 0, A.WZ), "y", A.XB[1] - 0.5, A.XB_CUP, A.FB0 - 0.5, A.FB0 + A.XB[2]), (300, 0, -HANG), (170e3, 170e3, 120e3))])
    # gimbal: held by the flexion bearing's inner ring (its hub) and the torque pins; the deviation bearing's cup
    # brings the hang and both wrist peaks
    out["gimbal"] = (A.gimbal, ring((0, 0, A.WZ), "y", 20, A.XB[0] + 0.5, A.FB0, A.FB0 + A.XB[2]),
                     [(ring((0, A.FY, A.WZ), "x", A.XB[1] - 0.5, A.XB_CUP, A.GX0 - A.XB[2], A.GX0), (300, 0, -HANG), (170e3, 170e3, 100e3))])
    # hand: held by the deviation bearing's inner ring (its hub); the finger's RB5013 cup (2026-12-23) brings the hang
    # (the hook's 0.93 kN) with the deviation peak (170), the finger peak (72) and a twist of 100 N.m
    held = ring((0, A.FY, A.WZ), "x", 20, A.XB[0] + 0.5, A.GX0 - A.XB[2], A.GX0)
    cup = ring((0, 0, A.FZ), "y", A.XB[1] - 0.5, 45, A.FO_Y + A.FBR[0], A.FO_Y + A.FBR[1])
    out["hand"] = (A.hand, held, [(cup, (300, 0, -HANG), (170e3, 72e3, 100e3))])
    # hook: held by the finger bearing's inner ring (its hub); the rung pulls the throat (on the lip) with the hang
    hub = ring((0, 0, A.FZ), "y", 22, A.XB[0] + 0.5, A.FO_Y + A.FBR[0], A.FO_Y + A.FBR[1])
    throat = (lambda P: (P[:, 2] > A.FZ - A.HOOK_B + A.HOOK_T - 2.1) & (P[:, 2] < A.FZ - A.HOOK_B + A.HOOK_T + 1.5)
              & (P[:, 0] < -A.HOOK_T / 2 - 5))
    out["hook"] = (A.hook, hub, [(throat, (0, 0, HANG), (0, 0, 0))])
    out["hook one-hand catch"] = (A.hook, hub, [(throat, (0, 0, 3 * weight), (0, 0, 0))])
    # the latch holding 3 g on one hand (docs/design_review/2026-12-05): the rung shallow on the lip (43.4 mm out), one
    # tooth on the pawl, whose pin loads the two cheeks and whose heel the stop; the finger's bearing the rest
    n = np.array([.72960717, 0, .68386649])                               # the tooth's face normal
    tooth, heel = 3 * weight * 43.4 / 32.9 * n, 6708.3 * (3 * weight / 3531.6)
    pawl_y, (px, pz) = A.FO_Y + 26.5, A.PAWL["pivot"]
    c = np.array([0, A.FO_Y + sum(A.FBR) / 2, A.FZ])
    # each cheek bears on the bore's half the pin is pushed into (+x)
    lug = lambda y: (lambda P, r=ring((px, 0, pz), "y", 5, 7.5, *y): r(P) & (P[:, 0] > px))
    stop = lambda P: (np.abs(P[:, 0] + 34.5) < 1.6) & (P[:, 2] > A.FZ + 53) & (P[:, 2] < A.FZ + 59) & (np.abs(P[:, 1] - pawl_y) < 13)
    for finger in (-50, 5):
        a = np.radians(finger + .25)
        rung = 3 * weight * np.array([np.sin(a), 0, np.cos(a)])
        for pad in (-15, 15):
            m = np.cross([0, A.FY + pad - c[1], 0], rung) - np.cross([0, pawl_y - c[1], 0], tooth)
            out["hand locked %+d %+d" % (finger, pad)] = (A.hand, held, [
                (cup, tuple(rung - tooth), tuple(m)), (stop, (-heel, 0, 0), (0, 0, 0)),
                *[(lug(y), tuple((tooth + [heel, 0, 0]) / 2), (0, 0, 0)) for y in
                  ((A.FO_Y + 5, A.FO_Y + 13), (A.FO_Y + 39.5, A.FO_Y + 48.5))]])
    return out


def check(name, case, pitch=None):
    pitch = pitch or PITCH.get(name, 2.0)
    make, fixed, loads = case
    part = make()
    if len(part.solids()) > 1:      # bolted plates as bonded: fused first (2026-12-01: a compound's touching faces
        part = functools.reduce(lambda a, b: a + b, part.solids())   # broke voxelize's parity fill, the chest 4 pieces)
    t = time.time()
    m = Model(voxelize(part, pitch), pitch)
    fx = m.region(fixed)
    ld = [(m.region(f), F, M) for f, F, M in loads]
    if len(fx) == 0 or any(len(i) == 0 for i, _, _ in ld):
        return dict(name=name, error="empty region: fixed %d, loads %s" % (len(fx), [len(i) for i, _, _ in ld]))
    u = m.solve(fx, ld)
    if m.info != 0:
        return dict(name=name, error=f"solver did not converge (status {m.info})")
    r = m.report(u)
    r.update(name=name, mass=part.volume * AL7075, secs=time.time() - t, ok=r["stress"] * FACTOR <= ALLOW)
    return r


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mass-kg", type=float, help="design mass, at least the rounded-up model mass")
    parser.add_argument("--pitch", type=float, help="voxel size in mm")
    parser.add_argument("parts", nargs="*")
    args = parser.parse_args()
    C = cases(args.mass_kg)
    for n in (args.parts or list(C)):
        r = check(n, C[n], args.pitch)
        if "error" in r:
            print("%-14s %s" % (n, r["error"]))
            continue
        print("%-14s %5.0f g  stress %4.0f x %.1f = %4.0f MPa (%s)  deflection %.2f mm  at %s  [%d elems, %.0f s%s]"
              % (n, r["mass"], r["stress"], FACTOR, r["stress"] * FACTOR, "OK" if r["ok"] else "OVER", r["defl"],
                 np.round(r["peak_at"]).astype(int).tolist(), r["elems"], r["secs"], "" if r["cg"] == 0 else ", cg %d" % r["cg"]))
