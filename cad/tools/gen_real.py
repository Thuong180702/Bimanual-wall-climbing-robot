"""Write urdf/real/: the locked real robot (cad/src/real, ~115.6 kg, ENCOS / CubeMars / MyActuator on
one 48 V bus) as a MuJoCo scene in the same corridor, with the same sensors and the same interface
as the paper's v2 robot (urdf/scene.xml): v2's 17 drives first, in v2's order, names, axes and
ranges, then the 12 leg drives.

    python cad/tools/gen_real.py            # urdf/real/{scene.xml, _actuators.json, meshes/}
    python urdf/_gen_keyframe.py --write    # with ROBOT=real: the stowed hang
    python cad/tools/check_full.py real     # what the model must be

Every link frame is the pelvis frame turned with the robot at its zero pose (x toward the wall, y
left, z up), its origin on the joint's axis; the hooks are turned 180 deg about z, as v2's are
(spec.MOUNT_ROT), so the hook-local throat, pad and finger numbers the RL task uses hold as they are.

Masses: each drawn part's own volume at its alloy's density (7075, steel for rods, pins and the
ankle cross, 6061 for the guard tube), each actuator its catalogue mass over its drawn envelope,
the bay's boards and the backpack their stated masses, and HARNESS spread over every link.

Collision: an actuator is the cylinder its envelope fits; a drawn part is its convex hull (MuJoCo
hulls a mesh anyway); the guard tube is capsules along its centre line; the hooks are v2's two
boxes verbatim (rl.lessons patches those lines). The legs (contype 2) meet only the robot, never a
wall or a rung: in climbing they swing in the air, and touching anything ends the episode by a
geometric test in the task, not by contact (docs/superpowers/plans/2026-11-27-legs-climbing.md, D2).
"""
import json, math, os, sys, tempfile

import numpy as np
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "cad", "src"))
sys.path.insert(0, HERE)
from cadgen import build123d as bd                                   # noqa: E402  (kernel first)
from OCP.BRepGProp import BRepGProp                                  # noqa: E402
from OCP.GProp import GProp_GProps                                   # noqa: E402
from real import arm as A, calf as K, hip as H, pelvis as P, thigh as T, torso as TO   # noqa: E402
from real.encos import body as encos                                 # noqa: E402
from size_actuators import CAT                                       # noqa: E402

OUT = os.path.join(ROOT, "urdf", "real")
V2 = os.path.join(ROOT, "urdf", "scene.xml")
AL7075, STEEL, AL6061 = 2.81e-6, 7.85e-6, 2.70e-6     # kg / mm^3
# ponytail: harness, fasteners, bearings and pins are not drawn; the locked spec puts them at
# ~3.5 kg (98.3 drawn -> ~101.8). Spread over every link in proportion to its mass (COMs kept).
HARNESS = 3.5
WAIST_BEARING = 0.35                                   # kg, crossed roller RB12016 class (locked spec 1)
# (2026-11-30) the bearings added round the drives since (drawn rings, their catalogue / estimated masses; no
# collision geoms: each sits inside its link's own hull). Kaydon-class thin sections: steel rings ~70 % filled.
BEARING_KG = {"KD045XP0": 0.35, "KD060XP0": 0.46, "RB5013": 0.27}
# (2026-11-30 build audit) the linkages' supports per leg: 2 x HK3012 + IR, 2 x HK2512 + IR, 2 x 6004, 2 x GE16E,
# 2 x GE10E, 2 x SI10E, 2 high-misalignment rod ends: ~0.35 kg, booked on the calf (ponytail: not split by link)
LINKAGE_BEARINGS_KG = 0.15         # 2026-12-01: the ankle's only (2 x 6004, 2 x SI10E, 2 rod ends); hip roll and knee direct
NO_GEOM = ("linkage bearings", "roll RB7013", "pitch RB7013", "knee RB7013", "forearm bearing KD045XP0", "forearm bearing nut", "wrist flexion bearing RB5013", "deviation bearing RB5013",
           "wrist flexion torque pins", "deviation torque pins", "hip yaw bearing KD045XP0",
           "finger bearing RB5013", "finger clamp disc", "finger torque pins",
           "finger ratchet", "finger pawl", "finger pawl pin", "finger pawl retainer", "finger latch spring", "finger latch solenoid", "MC115 readhead", "MRA115 ring", "encoder cap crank", "encoder cap foot", "MB080 readhead", "MRA080 ring")
TOL, ANG = 1.0, 0.8                                    # visual tessellation, mm / rad (2026-11-30: coarser, a training model)

# joint -> (catalogue key, linkage ratio, actuators, its gear ratio, body diameter mm for the rotor).
# ponytail: a linkage's ratio is taken constant at its smallest over the range (hip roll 1.40,
# knee 1.11 (four-bar re-searched 2026-11-30), ankle nominal gear used for rotor inertia and damping).
# The ankle's force ranges below account for the two shared crank motors and rod load.
DRIVE = {"waist_yaw": ("EC-A8112-18", 1.0, 1, 18.0, 105), "shoulder_flexion": ("EC-A13720-11.4", 1.0, 1, 11.4, 170),
         "shoulder_abduction": ("X15-450@48V", 1.0, 1, 20.25, 166), "shoulder_rotation": ("EC-A13720-11.4", 1.0, 1, 11.4, 170),
         "elbow": ("X15-450@48V", 1.0, 1, 20.25, 166), "forearm_roll": ("AK80-64", 1.0, 1, 64.0, 98),
         "wrist_flexion": ("AKE90-8", 1.0, 1, 8.0, 107.5), "wrist_deviation": ("AKE90-8", 1.0, 1, 8.0, 107.5),
         "finger": ("AK60-39", 1.0, 1, 39.0, 79), "hip_yaw": ("EC-A8112-18", 1.0, 1, 18.0, 105),
         "hip_roll": ("EC-A10020-24", 1.0, 1, 24.0, 124), "hip_pitch": ("EC-A10020-24", 1.0, 1, 24.0, 124),
         "knee": ("EC-A10020-24", 1.0, 1, 24.0, 124), "ankle_pitch": ("AKE90-8", 1.40, 2, 8.0, 107.5),
         "ankle_roll": ("AKE90-8", K.YFOOT / K.RC, 2, 8.0, 107.5)}
# position-servo stiffness: v2's (urdf/_gen_scene.KP) per N.m of the joint's peak torque, by role
KP_PER_NM = {"waist_yaw": 800 / 72, "shoulder_flexion": 800 / 120, "shoulder_abduction": 800 / 120,
             "shoulder_rotation": 500 / 120, "elbow": 500 / 120, "forearm_roll": 200 / 72,
             "wrist_flexion": 150 / 72, "wrist_deviation": 150 / 72, "finger": 200 / 24,
             "hip_yaw": 500 / 72, "hip_roll": 800 / 120, "hip_pitch": 800 / 120, "knee": 800 / 120,
             "ankle_pitch": 300 / 172.8, "ankle_roll": 300 / 153.4}
# the locked spec's leg ranges (deg, left; mirrored for the right about x and z). Hip pitch past -100
# wants hip roll <= 15 and the ankle roll is -30..30 only with the toe down: ponytail, the narrower
# toe-up roll range all the time, the hip coupling not modelled (the legs fold back, never past -100).
# Hip pitch -110 (was -125, 2026-11-30): the yaw bearing's cup meets the thigh past -110 at roll 0 (-105 at 15).
LEG_RANGE = {"hip_yaw": (-45, 35), "hip_roll": (-20, 45), "hip_pitch": (-110, 30), "knee": (0, 125),
             "ankle_pitch": K.PITCH_RANGE, "ankle_roll": K.ROLL_RANGE}
LEG_BODIES = ("hip_yaw", "hip_roll", "thigh", "calf", "ankle", "foot")


def role(joint):
    """'shoulder_L_flexion' -> 'shoulder_flexion', 'hip_R_yaw' -> 'hip_yaw', 'knee_L' -> 'knee'"""
    return "_".join(p for p in joint.split("_") if p not in ("L", "R"))


# ------------------------------------------------------------------ the parts, by link
def left_links():
    """{link: (anchor mm in the pelvis frame, [(part, solid mm, density kg/mm3 or ('kg', mass))])}
    for the centre links and the LEFT limbs, all at the zero pose in the pelvis frame"""
    lp = P.leg_parts()
    leg = lambda s: bd.Pos(0, P.HY, 0) * s                 # leg frame -> pelvis frame
    calf = lambda s: leg(bd.Pos(0, 0, T.ZKN) * s)          # calf frame -> pelvis frame
    act = lambda key, s: (s, ("kg", CAT[key][3]))
    from real import encoders as EN
    W, WB, FL, FD = A.wrist_actuators(), A.wrist_bearings(), A.finger_latch(), A.finger_drive_parts()
    cr = K.ankle_cranks(0.0, 0.0)
    steel = lambda n: n.endswith("rod") or "RB7013" in n or n == "cross"
    def chest_density(name):
        if name.startswith(("anchor retainer", "anchor dowel")):
            return STEEL
        return AL7075

    chest_parts = TO.chest_parts()
    extras = [n for n in chest_parts if n.startswith(("power ", "anchor "))]
    chest_core = bd.Compound([p for n,p in chest_parts.items() if n not in extras])
    L = {
        "base_link": ((0, 0, 0), [
            ("pelvis", P.pelvis(), AL7075),
            ("waist A8112",) + act("EC-A8112-18", P.waist_actuator()),
            ("waist bearing", P.waist_bearing(), ("kg", WAIST_BEARING)),
            ("hip yaw A8112 L",) + act("EC-A8112-18", leg(H.actuators()["yaw A8112"])),
            ("hip yaw A8112 R",) + act("EC-A8112-18", bd.mirror(leg(H.actuators()["yaw A8112"]), bd.Plane.XZ))]),
        "torso_upper": ((0, 0, P.ZW), [("chest", chest_core, AL7075), ("head pedestal", TO.head_mount(), AL7075)]
                        + [(n, chest_parts[n], chest_density(n)) for n in extras]
                        + [("shoulder A13720 " + s,) + act("EC-A13720-11.4", a) for s, a in TO.shoulder_actuators().items()]
                        + [(n, bd.Pos(*c) * bd.Box(*sz), ("kg", kg)) for n, (c, sz, kg) in TO.bay().items()]
                        + [(n, l, ("kg", TO.AIRY[2])) for n, l in TO.lidars().items()]
                        + [("guard tube", TO.cage()["guard tube"], AL6061), ("guard clamps", TO.cage()["guard clamps"], AL7075)]),
        "shoulder_L": ((0, TO.SY, TO.ZS), [("shoulder bracket", A.shoulder_bracket(), AL7075),
                                           ("abduction X15-450",) + act("X15-450@48V", A.abduction_actuator())]),
        "upper_arm_L": ((0, A.ABD_Y, TO.ZS), [("upper arm", A.upper_arm(), AL7075),
                                              ("rotation A13720",) + act("EC-A13720-11.4", A.rotation_actuator())]),
        "humerus_rot_L": ((0, A.ABD_Y, A.ROT_Z), [("humerus", A.humerus(), AL7075),
                                                  ("elbow X15-450",) + act("X15-450@48V", A.elbow_actuator())]),
        "fore_arm_L": ((0, A.EY, A.ELB_Z), [("forearm", A.forearm(), AL7075),
                                               ("MRA115 ring", EN.ring(*EN.ROLL), ("kg", 0.045)),
                                               ("forearm roll AK80-64",) + act("AK80-64", A.roll_actuator()),
                                               ("forearm bearing KD045XP0", A.forearm_bearing(), ("kg", BEARING_KG["KD045XP0"])),
                                               ("forearm bearing nut", A.forearm_bearing_parts()["forearm bearing nut"], STEEL)]),
        "forearm_rot_L": ((0, A.FY, A.FR_Z), [("wrist link", A.wrist_link(), AL7075),
                                                 ("MB080 readhead", EN.head(*EN.WFL), ("kg", 0.004)),
                                                 ("MC115 readhead", EN.head(*EN.ROLL), ("kg", 0.005)),
                                                 ("wrist flexion AKE90-8",) + act("AKE90-8", W["wrist flexion"]),
                                                 ("wrist flexion bearing RB5013", WB["wrist flexion bearing"][1], ("kg", BEARING_KG["RB5013"]))]),
        "wrist_L": ((0, A.FY, A.WZ), [("gimbal", A.gimbal(), AL7075),
                                         ("MB080 readhead", EN.head(*EN.WDEV), ("kg", 0.004)),
                                         ("MRA080 ring", EN.ring(*EN.WFL), ("kg", 0.026)),
                                         ("wrist deviation AKE90-8",) + act("AKE90-8", W["wrist deviation"]),
                                         ("deviation bearing RB5013", WB["deviation bearing"][1], ("kg", BEARING_KG["RB5013"])),
                                         ("wrist flexion torque pins", WB["wrist flexion torque pins"][1], STEEL)]),
        "wrist_dev_L": ((0, A.FY, A.WZ), [("hand", A.hand(), AL7075),
                                             ("MRA080 ring", EN.ring(*EN.WDEV), ("kg", 0.026)),
                                             ("finger AK60-39",) + act("AK60-39", A.finger_actuator()),
                                             ("gauge node", A.gauge_node(), ("kg", 0.012)),
                                             ("deviation torque pins", WB["deviation torque pins"][1], STEEL),
                                             ("finger bearing RB5013", FD["finger bearing RB5013"][1], ("kg", BEARING_KG["RB5013"])),
                                             ("finger pawl", FL["finger pawl"], STEEL), ("finger pawl pin", FL["finger pawl pin"], STEEL),
                                             ("finger pawl retainer", FL["finger pawl retainer"], STEEL),
                                             ("finger latch spring", FL["finger latch spring"], STEEL),
                                             ("finger latch solenoid", FL["finger latch solenoid"], ("kg", 0.026))]),
        "hook_L": ((0, A.FY, A.FZ), [("hook", A.hook(), AL7075), ("finger ratchet", A.finger_ratchet(), STEEL),
                                       ("finger clamp disc", FD["finger clamp disc"][1], STEEL),
                                       ("finger torque pins", FD["finger torque pins"][1], STEEL)]),
        "hip_yaw_L": ((H.XY, P.HY, 0), [(n, leg(s), STEEL if steel(n) else AL7075) if not n.endswith("act") else
                                     (n,) + act("EC-A10020-24", leg(s)) for n, s in lp["yaw"].items()]
                      + [("hip yaw bearing KD045XP0", leg(bd.Pos(H.XY, 0, H.YB_Z0 + H.YB[2] / 2) * (bd.Cylinder(H.YB[1], H.YB[2]) -
                                                                                                    bd.Cylinder(H.YB[0], H.YB[2] + 1))),
                          ("kg", BEARING_KG["KD045XP0"]))]),
        "hip_roll_L": ((0, P.HY, 0), [(n, leg(s), STEEL if steel(n) else AL7075) if not n.endswith("act") else
                                      (n,) + act("EC-A10020-24", leg(s)) for n, s in lp["roll"].items()]),
        "thigh_L": ((0, P.HY, 0), [(n, leg(s), STEEL if steel(n) else AL7075) if not n.endswith("act") else
                                   (n,) + act("EC-A10020-24", leg(s)) for n, s in lp["pitch"].items()]),
        "calf_L": ((0, P.HY, T.ZKN), [("calf", calf(K.calf()), AL7075),
                                      ("encoder cap crank", calf(EN.cap(*EN.ANK_U[1:], flange=EN.CAP_CRANK)), AL7075),
                                      ("linkage bearings", calf(bd.Pos(*K.MU[:1], 0, K.MU[1]) * bd.Box(10, 10, 10)), ("kg", LINKAGE_BEARINGS_KG))]
                   + [(n,) + act("AKE90-8", calf(a)) for n, a in K.actuators().items()]
                   + [("ankle crank " + k, calf(bd.Pos(M[0], 0, M[1]) * bd.Rot(0, cr[k][0], 0) * bd.Pos(-M[0], 0, -M[1]) * K.crank(k)), AL7075)
                      for k, M in (("U", K.MU), ("L", K.ML))]
                   + [("ankle rod " + k, calf(K.rod(cr[k][1], cr[k][2])), STEEL) for k in "UL"]
                   + [("ankle support " + k, calf(K.ankle_support(k)), AL7075) for k in "UL"]),
        "ankle_L": ((0, P.HY, T.ZKN + K.AK[1]), [("cross", calf(K.cross()), STEEL)]),
        "foot_L": ((0, P.HY, T.ZKN + K.AK[1]), [("foot", calf(K.foot()), AL7075),
                           ("encoder cap foot", calf(EN.cap(*EN.ANK_R[1:])), AL7075)]),
    }
    return L


TREE = [  # (joint, parent, child, axis); right-side joints follow the left's
    ("waist_yaw", "base_link", "torso_upper", (0, 0, 1))] + [
    (j % s, p % s if "%" in p else p, c % s, ax) for s in "LR" for j, p, c, ax in (
        ("shoulder_%s_flexion", "torso_upper", "shoulder_%s", (0, 1, 0)),
        ("shoulder_%s_abduction", "shoulder_%s", "upper_arm_%s", (1, 0, 0)),
        ("shoulder_%s_rotation", "upper_arm_%s", "humerus_rot_%s", (0, 0, 1)),
        ("elbow_%s", "humerus_rot_%s", "fore_arm_%s", (0, 1, 0)),
        ("forearm_%s_roll", "fore_arm_%s", "forearm_rot_%s", (0, 0, 1)),
        ("wrist_%s_flexion", "forearm_rot_%s", "wrist_%s", (0, 1, 0)),
        ("wrist_%s_deviation", "wrist_%s", "wrist_dev_%s", (1, 0, 0)),
        ("finger_%s", "wrist_dev_%s", "hook_%s", (0, 1, 0)))] + [
    (j % s, p % s if "%" in p else p, c % s, ax) for s in "LR" for j, p, c, ax in (
        ("hip_%s_yaw", "base_link", "hip_yaw_%s", (0, 0, 1)),
        ("hip_%s_roll", "hip_yaw_%s", "hip_roll_%s", (1, 0, 0)),
        ("hip_%s_pitch", "hip_roll_%s", "thigh_%s", (0, 1, 0)),
        ("knee_%s", "thigh_%s", "calf_%s", (0, 1, 0)),
        ("ankle_%s_pitch", "calf_%s", "ankle_%s", (0, 1, 0)),
        ("ankle_%s_roll", "ankle_%s", "foot_%s", (1, 0, 0)))]


# ------------------------------------------------------------------ mass properties, meshes
def hidden(name):
    """parts inside the robot (bay boards, bearings, pins, nuts, the gauge node): their mass counts, the visual
    mesh leaves them out (the harness is never drawn, only spread as mass). Each link is drawn as ONE mesh, the
    bolted parts of a link merged, as the published humanoid models do."""
    return (name in NO_GEOM or name == "gauge node" or name == "waist bearing"
            or (name in TO.bay() and name not in TO.EXTERNAL_BAY))


def solid_props(shape, density):
    """(kg, COM mm, inertia about the COM kg mm^2) of a solid; density kg/mm^3 or ('kg', mass)"""
    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape.wrapped, g)
    v = g.Mass()
    rho = density[1] / v if isinstance(density, tuple) else density
    c, M = g.CentreOfMass(), g.MatrixOfInertia()
    return v * rho, np.array([c.X(), c.Y(), c.Z()]), np.array([[M.Value(i + 1, j + 1) * rho for j in range(3)] for i in range(3)])


def mesh_of(shape, tmp):
    p = os.path.join(tmp, "part.stl")
    bd.export_stl(shape, p, tolerance=TOL, angular_tolerance=ANG)
    return trimesh.load(p, force="mesh")


def cylinder_of(mesh):
    """(radius, half length, centre, axis) of the cylinder a round actuator envelope fits"""
    c = mesh.bounding_box.centroid
    v = mesh.vertices - c
    w, e = np.linalg.eigh(v.T @ v)
    gap = [abs(w[0] - w[1]), abs(w[1] - w[2])]
    ax = e[:, 0] if gap[0] > gap[1] else e[:, 2]          # the odd one out of the three
    ax = ax / np.linalg.norm(ax)
    t = v @ ax
    c = c + ax * (t.max() + t.min()) / 2
    v = mesh.vertices - c
    t = v @ ax
    r = np.linalg.norm(v - np.outer(t, ax), axis=1).max()
    return r, (t.max() - t.min()) / 2, c, ax


def is_actuator(name):
    return any(k in name for k in ("A8112", "A10020", "A13720", "X15", "AKE90", "AK60", "AK80-64", " act"))


ROT_Z180 = np.diag([-1.0, -1.0, 1.0])


def build():
    """every link, both sides: {link: dict(anchor m, mass, com m, I kg m^2, vis trimesh m, geoms, parts)}"""
    links = {}
    with tempfile.TemporaryDirectory() as tmp:
        for link, (anchor, parts) in left_links().items():
            a = np.array(anchor, float)
            R = ROT_Z180 if link.startswith("hook") else np.eye(3)   # world -> link axes: R.T @ (p - a)
            M, S1, I0, vis, geoms = 0.0, np.zeros(3), np.zeros((3, 3)), [], []
            props = []
            for name, shape, rho in parts:
                m, c, I = solid_props(shape, rho)
                props.append((name, m, c, I))
                mesh = mesh_of(shape, tmp)
                mesh.vertices = (R.T @ (mesh.vertices - a).T).T / 1000.0     # link frame, m
                if not hidden(name):                                   # parts inside the shell: mass only, not drawn
                    vis.append(mesh)
                if link.startswith("hook") or name in ("guard clamps", "gauge node") or name in NO_GEOM or name in TO.bay() and name not in TO.EXTERNAL_BAY:
                    continue                                       # hooks: v2's boxes; bay boards sit inside the chest, the gauge node on the hand
                if name == "guard tube":
                    pts = [R.T @ (np.array(q) - a) / 1000.0 for q in TO.CAGE]
                    geoms += [("capsule", TO.TUBE[0] / 1000.0, p0, p1) for p0, p1 in zip(pts, pts[1:])]
                elif name in TO.EXTERNAL_BAY:
                    c0, sz, _ = TO.bay()[name]
                    geoms.append(("box", np.array(sz) / 2000.0, R.T @ (np.array(c0) - a) / 1000.0))
                elif is_actuator(name) or name in TO.LIDARS:
                    r, h, c0, ax = cylinder_of(mesh)
                    geoms.append(("cylinder", r, h, c0, ax))
                else:
                    geoms.append(("hull", mesh.convex_hull, occ_boxes(mesh)))
            for name, m, c, I in props:
                M += m
                S1 += m * c
            com = S1 / M
            for name, m, c, I in props:
                d = c - com
                I0 += I + m * (d @ d * np.eye(3) - np.outer(d, d))
            links[link] = dict(anchor=a / 1000, mass=M, com=R.T @ (com - a) / 1000, I=R.T @ I0 @ R * 1e-6,
                               vis=trimesh.util.concatenate(vis), geoms=geoms, parts=[(n, m) for n, m, _, _ in props])
    for link in [k for k in links if k.endswith("_L")]:          # the right limbs: the left mirrored about y
        L, S = links[link], np.diag([1.0, -1.0, 1.0])
        v = L["vis"].copy()
        v.vertices = v.vertices * (1, -1, 1)
        v.invert()
        g = []
        for gm in L["geoms"]:
            if gm[0] == "hull":
                h = gm[1].copy()
                h.vertices = h.vertices * (1, -1, 1)
                h.invert()
                ob = [(e, c * (1, -1, 1), S @ Rb @ S) for e, c, Rb in gm[2]]
                g.append(("hull", h, ob))
            elif gm[0] == "capsule":
                g.append(("capsule", gm[1], gm[2] * (1, -1, 1), gm[3] * (1, -1, 1)))
            elif gm[0] == "box":
                g.append(("box", gm[1], gm[2] * (1, -1, 1)))
            else:
                g.append(("cylinder", gm[1], gm[2], gm[3] * (1, -1, 1), gm[4] * (1, -1, 1)))
        links[link[:-2] + "_R"] = dict(anchor=L["anchor"] * (1, -1, 1), mass=L["mass"], com=L["com"] * (1, -1, 1),
                                       I=S @ L["I"] @ S, vis=v, geoms=g, parts=L["parts"])
    drawn = sum(L["mass"] for L in links.values())
    k = (drawn + HARNESS) / drawn
    for L in links.values():
        L["mass"] *= k
        L["I"] = L["I"] * k
    return links, drawn


def occ_boxes(mesh, kmax=4):
    """what a part hides from the lidars (rl.lidar's occ_* sites): the oriented boxes round its
    surface, split by k-means into up to kmax pieces, each one more kept only where it cuts the
    boxes' volume by a quarter. One box round an L-shaped part (the humerus: a top plate and an
    outboard one) is twice the part and hid 26 rung cells its hull does not at the lesson hangs.
    -> [(half extents, centre, rotation)] in the mesh's frame"""
    from scipy.cluster.vq import kmeans2
    v, _ = trimesh.remesh.subdivide_to_size(mesh.vertices, mesh.faces, 0.01)   # no face wider than 1 cm
    pts = np.unique(np.round(v, 6), axis=0)
    best, vol = None, np.inf
    for k in range(1, kmax + 1):
        lab = np.zeros(len(pts), int) if k == 1 else kmeans2(pts, k, minit="++", seed=0)[1]
        obs = [trimesh.PointCloud(pts[lab == j]).bounding_box_oriented for j in range(k) if (lab == j).sum() >= 4]
        if len(obs) != k:
            break
        w = sum(float(np.prod(o.primitive.extents)) for o in obs)
        if w < 0.75 * vol:
            best, vol = obs, w
    # A surface-only cluster can be planar. MuJoCo requires positive box
    # extents, including after the scene's 10 µm coordinate quantization.
    return [(np.maximum(o.primitive.extents / 2, 1e-5), o.primitive.transform[:3, 3].copy(),
             o.primitive.transform[:3, :3].copy()) for o in best]


# ------------------------------------------------------------------ the scene
def _quat(z, x=None):
    z = np.asarray(z, float) / np.linalg.norm(z)
    x = np.asarray(x if x is not None else ((1, 0, 0) if abs(z[0]) < 0.9 else (0, 1, 0)), float)
    x = x - z * (x @ z)
    x /= np.linalg.norm(x)
    q = np.zeros(4)
    import mujoco
    mujoco.mju_mat2Quat(q, np.column_stack([x, np.cross(z, x), z]).flatten())
    return q


def drive(joint):
    key, n, k, gear, dia = DRIVE[role(joint)]
    pk, rated, speed, mass, src = CAT[key]
    rotor = 0.5 * (0.20 * mass) * (0.5 * dia / 2e3) ** 2           # urdf/_gen_scene.rotor_inertia's estimate
    peak = K.JOINT_TORQUE_LIMIT.get(role(joint), k * pk * n)
    # Scale the jointly feasible peak rectangle to the catalogue continuous motor torque.
    continuous = peak * rated / pk if role(joint) in K.JOINT_TORQUE_LIMIT else k * rated * n
    return dict(motor=("%d x %s" % (k, key) if k > 1 else key) + (", linkage %.3f" % n if n != 1 else ""),
                peak_Nm=peak, rated_Nm=continuous, noload_rad_s=speed / n,
                armature=k * (gear * n) ** 2 * rotor, frictionloss=k * 0.8 * gear / 36.0 * n, source=src)


# arm ranges that differ from v2's (deg, left): the elbow folds to -100 (2026-12-01 sweep, layout C: at -105 the
# outboard L humerus meets the wrist link at every roll; past -95 with the forearm rolled <= -40 the wrist link meets
# the rotation drive's face, left to the sim's self-collision)
ARM_RANGE = {"elbow": (-100, 0)}


def joint_range(joint, v2):
    import mujoco
    r = role(joint)
    if r in ARM_RANGE:
        return tuple(math.radians(v) for v in ARM_RANGE[r])
    if r in LEG_RANGE:
        lo, hi = LEG_RANGE[r]
        if "_R" in joint and r in ("hip_yaw", "hip_roll", "ankle_roll"):
            lo, hi = -hi, -lo
        return math.radians(lo), math.radians(hi)
    return tuple(v2.jnt_range[v2.joint(joint).id])


def scene(links, drawn):
    import mujoco
    v2 = mujoco.MjModel.from_xml_path(V2)
    txt = open(V2).read()
    world = txt[txt.index("  <worldbody>"):txt.index("    <!-- ===== robot ===== -->")]
    kids = {}
    for j in TREE:
        kids.setdefault(j[1], []).append(j)
    acts, assets, contact = [], [], []

    def geom_lines(link, ind, leg):
        out, occ = [], []
        cls = ' contype="2" conaffinity="2"' if leg else ""
        for i, g in enumerate(links[link]["geoms"]):
            if g[0] == "hull":
                nm = "%s_col_%d" % (link, i)
                g[1].export(os.path.join(OUT, "meshes", nm + ".stl"))
                assets.append('    <mesh name="%s" file="%s.stl"/>' % (nm, nm))
                out.append('<geom class="col" type="mesh" mesh="%s"%s/>' % (nm, cls))
                for e, c, Rb in g[2]:
                    q = np.zeros(4)
                    mujoco.mju_mat2Quat(q, np.ascontiguousarray(Rb).flatten())
                    occ.append(("box", e, c, q))
            elif g[0] == "cylinder":
                r, h, c, ax = g[1], g[2], g[3], g[4]
                a, b = c - ax * h, c + ax * h
                out.append('<geom class="col" type="cylinder" size="%.5f" fromto="%s"%s/>'
                           % (r, " ".join("%.5f" % v for v in np.r_[a, b]), cls))
                occ.append(("cylinder", (r, h), c, _quat(ax)))
            elif g[0] == "capsule":
                r, a, b = g[1], g[2], g[3]
                out.append('<geom class="col" type="capsule" size="%.5f" fromto="%s"%s/>'
                           % (r, " ".join("%.5f" % v for v in np.r_[a, b]), cls))
                occ.append(("capsule", (r, np.linalg.norm(b - a) / 2), (a + b) / 2, _quat(b - a)))
            else:
                h, c = g[1], g[2]
                out.append('<geom class="col" type="box" size="%.5f %.5f %.5f" pos="%.5f %.5f %.5f"%s/>' % (*h, *c, cls))
                occ.append(("box", h, c, np.array([1.0, 0, 0, 0])))
        if link.startswith("hook"):
            # 14 mm shoe. Rung-contact faces at x=6 and z=-98 mm in hook axes.
            out += ['<geom class="col" type="box" size="0.00700 0.03250 0.05600" pos="-0.00100 0.00000 -0.05600"/>',
                    '<geom class="col" type="box" size="0.02000 0.03250 0.00700" pos="0.02600 0.00000 -0.10500"/>',
                    '<geom class="col" type="cylinder" size="0.02600" fromto="0 -0.015 0 0 0.015 0"/>']
            occ += [("box", (0.007, 0.0325, 0.056), (-.001, 0, -0.056), np.array([1.0, 0, 0, 0])),
                    ("box", (0.020, 0.0325, 0.007), (0.026, 0, -0.105), np.array([1.0, 0, 0, 0]))]
        for i, (typ, sz, pos, q) in enumerate(occ):
            out.append('<site name="occ_%s_%d" type="%s" group="5" size="%s" pos="%.5f %.5f %.5f" quat="%.6f %.6f %.6f %.6f"/>'
                       % (link, i, typ, " ".join("%.5f" % v for v in sz), *pos, *q))
        return out

    def emit(link, ind, joint):
        p = "  " * ind
        Lk = links[link]
        leg = link.rsplit("_", 1)[0] in LEG_BODIES
        if joint is None:
            out = ['%s<body name="%s" pos="0 0 0.30">' % (p, link), '%s  <freejoint name="floating_base"/>' % p]
        else:
            jn, par, _, ax = joint
            off = Lk["anchor"] - links[par]["anchor"]
            if par.startswith("hook"):
                off = ROT_Z180.T @ off
            turn = ' quat="0 0 0 1"' if link.startswith("hook") else ""
            out = ['%s<body name="%s" pos="%.6f %.6f %.6f"%s>' % (p, link, *off, turn)]
            lo, hi = joint_range(jn, v2)
            dv = drive(jn)
            out.append('%s  <joint name="%s" type="hinge" axis="%d %d %d" range="%.5f %.5f" armature="%.6g" frictionloss="%.4g"/>'
                       % (p, jn, *ax, lo, hi, dv["armature"], dv["frictionloss"]))
            acts.append((jn, lo, hi, dv))
        I = Lk["I"]
        out.append('%s  <inertial pos="%.6f %.6f %.6f" mass="%.6f" fullinertia="%.9g %.9g %.9g %.9g %.9g %.9g"/>'
                   % (p, *Lk["com"], Lk["mass"], I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]))
        Lk["vis"].export(os.path.join(OUT, "meshes", link + ".stl"))
        assets.append('    <mesh name="%s" file="%s.stl"/>' % (link, link))
        out.append('%s  <geom class="vis" mesh="%s"/>' % (p, link))
        out += ["%s  %s" % (p, x) for x in geom_lines(link, ind, leg)]
        if link == "torso_upper":
            c, sz, _ = TO.bay()["IMU MTi-630"]
            c = (np.array(c) - Lk["anchor"] * 1000) / 1000
            out.append('%s  <site name="s_imu" type="box" pos="%.5f %.5f %.5f" size="%.5f %.5f %.5f"/>'
                       % (p, *c, *(np.array(sz) / 2000)))
            # each Airy's optical origin, z its axis. ponytail: the origin at half the dome's height
            # (RoboSense publishes no optical centre); measure it on the unit
            for n, ((x, z), el, az) in TO.LIDARS.items():
                ax = np.array(TO._axis(el, az))
                o = (np.array([x, 0.0, z]) + ax * TO.AIRY[1] / 2 - Lk["anchor"] * 1000) / 1000
                out.append('%s  <site name="%s" type="sphere" size="0.006" group="4" pos="%.5f %.5f %.5f" quat="%.6f %.6f %.6f %.6f"/>'
                           % (p, n.replace(" ", "_").replace("-", "_"), *o, *_quat(ax)))
        if link.startswith("hook_"):
            sd = link[-1]
            out += ['%s  <site name="s_ft_%s" type="sphere" pos="0 0 0" size="0.008"/>' % (p, sd),
                    '%s  <site name="s_grip_%s" type="box" pos="%.5f 0 %.5f" size="%.5f %.5f %.5f"/>'
                    % (p, sd, 0.006 + 0.020, -(0.110 - 0.012) / 2 - 0.010, 0.020 + 0.004, 0.0325, (0.110 - 0.012) / 2 + 0.014)]
        for j in kids.get(link, []):
            out += emit(j[2], ind + 1, j)
        out.append("%s</body>" % p)
        return out

    tree = emit("base_link", 3, None)
    par = {c: p_ for _, p_, c, _ in TREE}
    for c, p_ in par.items():                 # hulls of whole parts are fuller than the parts: a body and
        if p_ in par:                         # its grandparent sit inside each other's hulls at the joints
            contact.append('    <exclude body1="%s" body2="%s"/>' % (par[p_], c))
    total = sum(L["mass"] for L in links.values())
    L = ['<mujoco model="bimanual_wall_climber_scene">',
         '  <!-- Frame: +X toward the front wall, +Y left, +Z up. No floor (by request). -->',
         '  <!-- Generated by cad/tools/gen_real.py from cad/src/real - do not hand-edit. -->',
         '  <compiler angle="radian" meshdir="meshes/" autolimits="true"/>',
         '  <!-- Robot: the locked real robot, %.4f kg (%.2f drawn + %.1f harness). -->' % (total, drawn, HARNESS),
         '  <option timestep="0.002" integrator="implicitfast"/>',
         '  <statistic center="0 0.3 1.0" extent="3.5"/>',
         '  <visual><global azimuth="150" elevation="-15" offwidth="1600" offheight="1200"/><quality shadowsize="4096"/></visual>',
         '', '  <asset>',
         '    <material name="alu"  rgba="0.75 0.76 0.78 1"/>',
         '    <material name="wall" rgba="0.34 0.36 0.40 1"/>',
         '    <material name="rung" rgba="0.85 0.55 0.15 1"/>']
    body = "\n".join(tree)
    L += assets + ['  </asset>', '', '  <default>',
                   '    <default class="vis">',
                   '      <geom type="mesh" material="alu" contype="0" conaffinity="0" group="1"/>',
                   '    </default>',
                   # conaffinity 3: the body and the arms meet the walls and rungs (1) and the legs (2)
                   '    <default class="col">',
                   '      <geom group="3" rgba="0.5 0.6 0.9 0.35" friction="1.0 0.02 0.001" conaffinity="3"/>',
                   '    </default>',
                   '    <default class="hold">',
                   '      <geom type="cylinder" material="rung" friction="1.2 0.02 0.001"/>',
                   '    </default>',
                   '    <joint damping="0.15"/>',
                   '  </default>', '',
                   world + '    <!-- ===== robot ===== -->', body, '  </worldbody>', '',
                   '  <contact>'] + contact + ['  </contact>', '', '  <actuator>']
    for jn, lo, hi, dv in acts:
        L.append('    <position name="act_%s" joint="%s" kp="%g" dampratio="1" ctrlrange="%.5f %.5f" forcerange="-%g %g"/>   <!-- %s -->'
                 % (jn, jn, round(KP_PER_NM[role(jn)] * dv["peak_Nm"]), lo, hi, dv["peak_Nm"], dv["peak_Nm"], dv["motor"]))
    L += ['  </actuator>', '', '  <sensor>']
    L += ['    <jointpos name="enc_%s" joint="%s"/>' % (j, j) for j, *_ in acts]
    L += ['    <jointvel name="vel_%s" joint="%s"/>' % (j, j) for j, *_ in acts]
    L += ['    <actuatorfrc name="tau_%s" actuator="act_%s"/>' % (j, j) for j, *_ in acts]
    L += ['    <jointlimitfrc name="lim_%s" joint="%s"/>' % (j, j) for j, *_ in acts]
    L += ['    <accelerometer name="imu_acc"  site="s_imu"/>',
          '    <gyro          name="imu_gyro" site="s_imu"/>',
          '    <magnetometer  name="imu_mag"  site="s_imu"/>',
          '    <framequat   name="imu_quat"    objtype="site" objname="s_imu"/>',
          '    <velocimeter name="imu_vel"     site="s_imu"/>',
          '    <frameangvel name="imu_angvel"  objtype="site" objname="s_imu"/>',
          '    <frameangacc name="imu_angacc"  objtype="site" objname="s_imu"/>',
          '    <framelinacc name="imu_linacc"  objtype="site" objname="s_imu"/>',
          '    <framepos    name="torso_pos"   objtype="site" objname="s_imu"/>',
          '    <subtreecom    name="com_pos"    body="base_link"/>',
          '    <subtreelinvel name="com_vel"    body="base_link"/>',
          '    <subtreeangmom name="com_angmom" body="base_link"/>']
    for sd in "LR":
        L += ['    <force  name="ft_force_%s"  site="s_ft_%s"/>' % (sd, sd),
              '    <torque name="ft_torque_%s" site="s_ft_%s"/>' % (sd, sd),
              '    <touch  name="grip_%s"      site="s_grip_%s"/>' % (sd, sd)]
    L += ['  </sensor>', '</mujoco>', '']
    open(os.path.join(OUT, "scene.xml"), "w").write("\n".join(L))
    json.dump(dict(total_mass=total, drawn_mass=drawn, harness=HARNESS,
                   actuators={j: dict(lower=lo, upper=hi, **dv) for j, lo, hi, dv in acts},
                   links={k: dict(mass=v["mass"], com=list(v["com"]), parts=v["parts"]) for k, v in links.items()}),
              open(os.path.join(OUT, "_actuators.json"), "w"), indent=1)
    return total


def main():
    os.makedirs(os.path.join(OUT, "meshes"), exist_ok=True)
    links, drawn = build()
    total = scene(links, drawn)
    print("total mass %.4f kg (%.2f drawn + %.1f harness), %d links, %d joints" % (total, drawn, HARNESS, len(links), len(TREE)))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
