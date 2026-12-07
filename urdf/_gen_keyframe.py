"""Find and verify the v2 hanging keyframe, the way v1's was verified.

Put both hooks on rung_front_line_0 with the arms in the latching posture,
drop the robot onto them, let the servos settle it, then hold for 5 s and
measure the drift. Writes the settled qpos/ctrl back into scene.xml.
"""
import os, sys
import numpy as np, mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "cad", "src"))
if os.environ.get("ROBOT") == "real":                 # cad/tools/gen_real.py, not lib.spec's
    OUT_DIR = "urdf/real"
else:
    from lib.spec import OUT_DIR                      # noqa: E402  urdf/, or urdf/full/
XML = os.path.join(HERE, "..", OUT_DIR, "scene.xml")
FLEX, ROLL = np.radians(-160.0), np.radians(5.0)

if OUT_DIR == "urdf/real":
    # settled on the grip pad every lesson puts on the hooks (rl.lessons.PAD): under 1008 N its
    # stiffer contact holds the rung 5 mm off where the bare hook's does, and a hang settled on the
    # bare hook jumped that far in a lesson's first 0.2 s
    sys.path.insert(0, os.path.join(HERE, ".."))
    from rl.lessons import PAD                        # noqa: E402
    _s = open(XML).read()
    for _a, _b in PAD:
        _s = _s.replace(_a, _b)
    _tmp = XML.replace("scene.xml", "_pad.xml")
    open(_tmp, "w").write(_s)
    m = mujoco.MjModel.from_xml_path(_tmp)
    os.remove(_tmp)
else:
    m = mujoco.MjModel.from_xml_path(XML)
d = mujoco.MjData(m)
J = [m.joint(i).name for i in range(m.njnt)
     if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]
QA = {n: m.joint(n).qposadr[0] for n in J}

# v1's latching posture since the hook re-mount (spec.MOUNT_ROT): arms overhead,
# shoulder rotation 0, the forearms rolled 5 deg toward each other. Rolled, not
# flexed at the wrist - roll mirrors to -roll across the sagittal plane, wrist
# flexion mirrors to itself, so "-5 / +5 of wrist flexion" tipped one hook
# forward and the other back: the hang settled at 208 N on one hook and 100 N on
# the other.
POSE = {"shoulder_L_flexion": FLEX, "shoulder_R_flexion": FLEX,
        "forearm_L_roll": -ROLL, "forearm_R_roll": ROLL}
# a robot with legs hangs with them stowed: thighs 30 deg back, away from the wall (spec.STOW)
POSE.update({"hip_%s_pitch" % s: np.radians(30.0) for s in "LR" if "hip_%s_pitch" % s in QA})
if OUT_DIR == "urdf/real":
    # the real robot's chest leans on the wall as it settles (its guard stands 194 mm ahead of the
    # shoulders) and pushes the rung along an open hook's lip and off its end in 3 s: it settles
    # with the fingers closed to climbing_env.GRIP_SET, as ClimbTask.reset secures them anyway
    POSE.update({"finger_L": np.radians(-25.0), "finger_R": np.radians(-25.0)})


def place():
    mujoco.mj_resetData(m, d)
    for n, v in POSE.items():
        d.qpos[QA[n]] = v
    d.qpos[3:7] = [1, 0, 0, 0]
    mujoco.mj_forward(m, d)
    # bring the mid-point of the two grip pads onto the rung axis
    g = m.geom("rung_front_line_0")
    rung = d.geom_xpos[g.id].copy()
    # ...at y = 0, not at the rung's own centre. Every lesson scene in rl/ is
    # laid out about y = 0 and its start rung reaches only a little past it;
    # settling at the rung's midpoint (y = 0.30) put the left hook 47 mm off
    # the end of lesson 1.35's start rung and the robot fell.
    rung[1] = 0.0
    pads = 0.5 * (d.site_xpos[m.site("s_grip_L").id]
                  + d.site_xpos[m.site("s_grip_R").id])
    d.qpos[0:3] += rung - pads
    d.qpos[2] -= 0.004                      # drop the throat onto the bar
    mujoco.mj_forward(m, d)


def hold(seconds, ctrl):
    n = int(seconds / m.opt.timestep)
    for _ in range(n):
        d.ctrl[:] = ctrl
        mujoco.mj_step(m, d)


if __name__ == "__main__":
    place()
    ctrl = np.array([d.qpos[QA[m.joint(m.actuator_trnid[i][0]).name]]
                     for i in range(m.nu)])
    hold(35.0, ctrl)   # the pendulum needs ~20 s to stop swinging; after that it
                       # holds to 0.04 mm per 5 s, which is what v1 reported as 0.0
    q0 = d.qpos.copy()
    # Back onto y = 0, where place() hung it. Where along the rung the settle
    # ends is not part of the hang: on about half of all masses within the
    # +-10 % training randomizes (this model's nominal ones among them) the left
    # hook chatters on the rung and walks the robot along it at 0.05 mm/s, and
    # 35 s of that put the start 1.5 mm to one side. The lessons are laid out
    # about y = 0 (rl.walls.HY) and the rung is the same all along.
    q0[1] = 0.0
    p0 = d.body("base_link").xpos.copy()
    hold(5.0, ctrl)
    p1 = d.body("base_link").xpos.copy()
    drift = np.linalg.norm(p1 - p0)
    ncon = d.ncon
    print("settled base at (%.4f %.4f %.4f)" % tuple(p0))
    print("drift over 5 s: %.4f mm      contacts: %d" % (drift * 1000, ncon))
    for s in "LR":
        f = d.sensor("ft_force_%s" % s).data
        print("  hand %s force %7.2f N   grip pad %6.2f N"
              % (s, np.linalg.norm(f), d.sensor("grip_%s" % s).data[0]))
    print("  weight %.2f N" % (m.body_subtreemass[m.body("base_link").id] * 9.81))
    if "--write" in sys.argv and drift < 0.01:
        key = ('  <keyframe>\n'
               '    <!-- Both hooks latched on rung_front_line_0 (z = 1.00). -->\n'
               '    <key name="hang_on_rung"\n'
               '         qpos="%s"\n'
               '         ctrl="%s"/>\n'
               '  </keyframe>\n'
               % (" ".join("%.6f" % v for v in q0),
                  " ".join("%.6f" % v for v in ctrl)))
        if OUT_DIR == "urdf/real":
            # Store a separate equilibrium for the bare CAD hook and the lesson grip pad.
            lesson_key = key.replace('name="hang_on_rung"', 'name="hang_with_pad"')
            m = mujoco.MjModel.from_xml_path(XML)
            d = mujoco.MjData(m)
            place()
            hold(35.0, ctrl)
            bare = d.qpos.copy()
            bare[1] = 0.0
            key = key.replace(" ".join("%.6f" % v for v in q0),
                              " ".join("%.6f" % v for v in bare))
            import re
            key = key.replace("  </keyframe>", re.search(r"    <key name=.*?/>", lesson_key, re.S)[0]
                              + "\n  </keyframe>")
        s = open(XML).read()
        import re
        s = re.sub(r"  <keyframe>.*?</keyframe>\n", "", s, flags=re.S)
        s = s.replace("</mujoco>", key + "</mujoco>")
        open(XML, "w").write(s)
        print("keyframe written into scene.xml")
