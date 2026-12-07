"""Whole-robot sizing in ONE fixed point, calibrated on the drawn CAD (2026-12-01).

Why the earlier rounds went in circles: size_actuators.py booked brackets at 0.25 kg per kg of actuator,
the drawn robot carries 0.38 (arms) and 1.2 (legs); with the real ratios the mass loop
    M = F + sum_j act_j(need_j(M)) + structure(M)
sits next to its divergence point (each extra kg of robot asks ~0.9 kg more), so every fix on one joint
pushed another under its margin. Here every joint, every mass term and the output-bearing ratings are
solved together, at the converged mass x CONTINGENCY, so a design that passes stays passing.

Calibration (urdf/real at 117.95 kg, 2026-11-30, and the quote export of every made part):
  arm needs = check_full real_arms (climbing envelope, one hook, legs stowed) per kg of robot;
  leg needs = the locked spec (jog 3.5 m/s, Schache et al. 2011, x 1.25 jumps / landings);
  made parts: torso 5.67, each arm 6.43, each leg 13.5 kg (linkages included), scaled with the load as
  (M / M0) ** STRUCT_EXP (0.5: lighter loads thin the walls, the clamp rings round the drives stay);
  fixed: battery, Jetson, lidars, boards, bearings, encoders 9.25 kg + harness 3.5 kg.

    python cad/tools/optimize_robot.py
"""
import itertools

M0 = 117.95
STRUCT_EXP = 0.5
CONTINGENCY = 1.05            # margins hold at 5 % over the converged mass
FIXED = 9.25 + 3.5
MADE = dict(torso=5.67, arm=6.43, leg=13.5)

# name: peak N.m, rated N.m, no-load rad/s at 48 V, kg, output-bearing moment rating N.m (None: unpublished)
CAT = {
    "AK60-39":     (72, 24, 10.3, 0.75, None),
    "A8112-18":    (90, 30, 16.4, 0.86, 98),
    "AK80-64":     (120, 48, 7.85, 0.85, None),
    "A10020-12":   (150, 50, 14.7, 1.362, None),
    "AKE90-8":     (170, 55, 22.0, 1.45, None),
    "A13715":      (320, 110, 14.1, 2.657, 300),
    "A10020-24":   (330, 100, 12.9, 2.18, 300),
    "A13720":      (400, 120, 14.6, 3.109, 300),
    "X15-450":     (450, 145, 8.3, 3.50, None),
}
# joint: (count, need N.m per kg of robot, margin, rated need N.m/kg, speed rad/s, drives, ratios allowed)
ARM_M, LEG_M = 1.3, 1.25
JOINTS = {
    "shoulder flexion":   (2, 328.9 / M0, ARM_M, 27.7 / 63.85, 7.08, 1, (1.0,)),
    "shoulder abduction": (2, 353.7 / M0, ARM_M, 1.8 / 63.85, 2.49, 1, (1.0,)),
    "shoulder rotation":  (2, 327.3 / M0, ARM_M, 0.7 / 63.85, 2.37, 1, (1.0,)),
    "elbow":              (2, 399.3 / M0, ARM_M, 18.4 / 63.85, 5.20, 1, (1.0,)),
    "forearm roll":       (2, 95.9 / M0, ARM_M, 0.4 / 63.85, 3.18, 1, (1.0,)),
    "wrist flexion":      (2, 162.9 / M0, ARM_M, 10.4 / 63.85, 3.20, 1, (1.0,)),
    "wrist deviation":    (2, 162.9 / M0, ARM_M, 1.0 / 63.85, 3.20, 1, (1.0,)),
    "finger":             (2, 53.1 / M0, ARM_M, 0.0, 3.30, 1, (1.0,)),   # the ratchet holds the hang
    "hip yaw":            (2, 0.61, LEG_M, 0.4 * 0.61, 6.0, 1, (1.0,)),
    "hip roll":           (2, 2.89, LEG_M, 0.4 * 2.89, 6.0, 1, (1.0, 1.4)),     # crank-rod-lever 1.4 (drawn)
    "hip pitch":          (2, 2.02, LEG_M, 0.4 * 2.02, 8.4, 1, (1.0,)),
    "knee":               (2, 3.12, LEG_M, 0.4 * 3.12, 8.4, 1, (1.0, 1.11)),    # four-bar >= 1.11 (drawn)
    "ankle":              (2, 2.94 / 0.85, LEG_M, 0.4 * 2.94 / 0.85, 10.5, 2, (1.0, 1.43)),  # two rods 1.43
    "waist":              (1, 29.0 / 87.9, LEG_M, 0.3, 3.0, 1, (1.0,)),
}
# bending on a drive's own output bearing, N.m per kg of robot (the drive must carry it or a support is drawn):
# hip pitch: the hip-roll moment crosses it (spec 1, 2026-11-30: ~430 N.m at 117.95 kg landing);
# shoulder abduction: 351 N.m at 112.6 kg in the envelope's corner (spec 1)
BENDING = {"hip pitch": 430.0 / M0, "shoulder abduction": 351.0 / 112.6}
NOW = {"shoulder flexion": "A10020-24", "shoulder abduction": "A13720", "shoulder rotation": "A13720",
       "elbow": "X15-450", "forearm roll": "A10020-12", "wrist flexion": "AKE90-8", "wrist deviation": "AKE90-8",
       "finger": "AK60-39", "hip yaw": "A8112-18", "hip roll": "A10020-24", "hip pitch": "A13720",
       "knee": "A13720", "ankle": "AKE90-8", "waist": "A8112-18"}
NOW_RATIO = {"hip roll": 1.4, "knee": 1.11, "ankle": 1.43}
SUPPORT_KG = 0.8              # a support bearing pair + its housing where a drive's own bearing is over its rating
BASE, BASE_BENDING, BASE_MADE = dict(JOINTS), dict(BENDING), dict(MADE)

# Running needs at another leg length (dynamic similarity, Alexander): at equal Froude number moments per kg
# go as the leg length, so the robot's leg L at 3.5 m/s matches a human (hip height LH) at 3.5 * sqrt(LH / L),
# whose per-kg moments come from Schache 2011 Table 1 (3.50 / 5.02 m/s, linear), times L / LH. The spec's
# numbers are Schache at 3.5 m/s with no length credit; LEG(1.0) = their ratio for today's 0.74 m leg.
SCHACHE = {"hip pitch": (2.02, 2.95), "knee": (3.12, 3.52), "ankle": (2.94, 3.55), "hip roll": (2.00, 2.42),
           "hip yaw": (0.49, 0.56)}
LH, L0 = 0.93, 0.74           # Schache's runners (~1.75 m: hip height 0.53 H); the drawn leg, hip to sole


def leg_factor(j, s):
    a, b = SCHACHE[j]
    L = L0 * s
    v = 3.5 * (LH / L) ** 0.5
    return (a + (b - a) * (v - 3.5) / (5.02 - 3.5)) * L / LH / a


def design(s=1.0, arm=1.0, elbow=1.0, hand=1.0, rod_wrist=False, similarity=False):
    """set JOINTS / BENDING / MADE for a robot scaled by s (legs, torso), its arm's shoulder-to-finger length by
    `arm`, the elbow-to-hook lever by `elbow`, the wrist-to-hook lever by `hand` (all over today's); hanging
    torques are M g x the hook's horizontal offset, so each goes with its lever; leg speeds as 1 / sqrt(s).
    rod_wrist: the two wrist drives in the forearm, both driving each axis through two rods (as the ankle): each
    drive carries (|t_flex| + |t_dev|) / 2 <= t_max sqrt(2) / 2, ratio up to 1.2"""
    global JOINTS, BENDING, MADE
    JOINTS = {}
    for j, v in BASE.items():
        if j.startswith("shoulder"):
            k = arm
        elif j == "elbow":
            k = elbow
        elif j.startswith(("wrist", "forearm")):
            k = hand
        elif j in SCHACHE:
            k = leg_factor(j, s) if similarity else s
        else:
            k = s
        w = v[4] if j.startswith(("shoulder", "elbow", "wrist", "forearm", "finger")) else v[4] / s ** 0.5
        JOINTS[j] = (v[0], v[1] * k, v[2], v[3] * k, w, v[5], v[6])
    if rod_wrist:
        v = JOINTS.pop("wrist flexion")
        JOINTS.pop("wrist deviation")
        JOINTS["wrist (2 rods)"] = (2, v[1] * 2 ** 0.5, v[2], v[3] * 2 ** 0.5, v[4] * 1.2, 2, (1.0, 1.2))
    rl = (leg_factor("hip roll", s) if similarity else 1.0) * s
    BENDING = {"hip pitch": BASE_BENDING["hip pitch"] * rl, "shoulder abduction": BASE_BENDING["shoulder abduction"] * arm}
    MADE = dict(torso=BASE_MADE["torso"] * s, arm=BASE_MADE["arm"] * arm, leg=BASE_MADE["leg"] * s)


def options(j, M):
    """every (actuator, ratio) meeting joint j at robot mass M, lightest first"""
    cnt, need, mg, cont, w, n, ratios = JOINTS[j]
    out = []
    for k, (pk, rt, sp, kg, brg) in CAT.items():
        for g in ratios:
            if n * pk * g < mg * need * M or n * rt * g < cont * M or sp / g < w:
                continue
            sup = j in BENDING and (brg is None or BENDING[j] * M > brg)   # its own bearing can't: a support
            out.append((n * kg + (SUPPORT_KG if sup else 0.0), k, g, sup))
    return sorted(out)


def mass(sel, M):
    act = sum(JOINTS[j][0] * (JOINTS[j][5] * CAT[k][3] + (SUPPORT_KG if sup else 0.0)) for j, (k, g, sup) in sel.items())
    s = (M / M0) ** STRUCT_EXP
    return FIXED + act + s * (MADE["torso"] + 2 * MADE["arm"] + 2 * MADE["leg"])


def solve(fixed=None):
    """converged robot: each joint the lightest option at M x CONTINGENCY (or the given choice); from
    below, so the loop stops at the LIGHTEST fixed point"""
    M = 30.0
    for _ in range(200):
        sel = {}
        for j in JOINTS:
            if fixed and j in fixed:
                sel[j] = fixed[j]
                continue
            o = options(j, M * CONTINGENCY)
            if not o:
                return None, M
            sel[j] = o[0][1:]
        M1 = mass(sel, M)
        if abs(M1 - M) < 1e-4:
            return sel, M1
        if M1 > 400:
            return None, M1
        M = M1
    return None, M


def margin(j, k, g, M, *_):
    cnt, need, mg, cont, w, n, _ = JOINTS[j]
    return n * CAT[k][0] * g / (need * M)


def report(title, sel, M):
    print("== %s: %.1f kg (margins at %.1f kg, +%d %%)" % (title, M, M * CONTINGENCY, round(100 * (CONTINGENCY - 1))))
    for j, (k, g, sup) in sel.items():
        mg = margin(j, k, g, M * CONTINGENCY)
        b = " bending %.0f / %s%s" % (BENDING[j] * M, CAT[k][4], " -> SUPPORT" if sup else "") if j in BENDING else ""
        print("  %-19s %s%-10s %s  margin %.2fx (target %.2f)%s%s" % (
            j, "2 x " if JOINTS[j][5] == 2 else "    ", k, "x%.2f" % g if g > 1 else "     ", mg, JOINTS[j][2],
            "" if mg >= JOINTS[j][2] else "  <-- SHORT", b))


if __name__ == "__main__":
    now = {j: (k, NOW_RATIO.get(j, 1.0), False) for j, k in NOW.items()}
    M = mass(now, M0)
    print("calibration: the drawn set at its own mass -> %.2f kg (CAD 117.95)" % M)
    sel, M = solve(fixed=now)
    report("drawn actuators, mass loop closed", now, M)
    for title, kw in (("free choice, today's size", {}),
                      ("today's size + running similarity + rod wrist", dict(similarity=True, rod_wrist=True)),
                      # 0.85 robot: arms 0.89 (A10020-24 abduction / rotation stack: upper arm 262 with an A13720
                      # elbow, forearm 203), the finger 85 mm under the wrist centre (no drive bodies there)
                      ("0.85 robot", dict(s=0.85, arm=0.89, elbow=0.87, hand=0.915, rod_wrist=True, similarity=True))):
        design(**kw)
        sel, M = solve()
        if sel is None:
            print("== %s: NO converged robot (the loop runs away past %.0f kg)" % (title, M))
        else:
            report(title, sel, M)
