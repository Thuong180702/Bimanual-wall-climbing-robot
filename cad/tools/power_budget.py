"""Electrical budget of the real robot (urdf/real): bus voltage against every driver's limit,
holding current at the two-hook hang (measured on the scene), the one-hook worst pose
(urdf/real/t_env.json), and how long the 12S4P pack lasts hanging (13S's 54.6 V is over the CubeMars drivers' 52 V).

    python cad/tools/power_budget.py

Copper loss is (tau / Km)^2 at the joint. Km (N.m/sqrt(W), at the output) is the vendor's for
the AKE90-8 and AK80-64, scaled by gearbox ratio and the stated transfer assumptions.
For other motor families Km is inferred from ASSUMED losses at
rated torque (ponytail: replace LOSS_AT_RATED with each vendor's R and Kt once ENCOS /
MyActuator send them).
"""
import json, math, os, sys, tempfile
from pathlib import Path
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
REAL = os.path.join(HERE, '..', '..', 'urdf', 'real')

# driver bus limits (V): CubeMars AK V3 driver 18-52 V (AK series module manual V3.0);
# MyActuator 72 V-input modules withstand 90 V (X series manual); ENCOS: not published, ask.
VMAX = {'AK60-39': 52.0, 'AKE90-8': 52.0, 'X15-450': 90.0, 'AK80-64': None, 'EC-A': None}
LOSS_AT_RATED = {'X15-450': 110.0, 'EC-A13720': 110.0, 'EC-A10020-24': 90.0,   # W, assumed
                 'EC-A10020-12': 60.0, 'EC-A8112': 50.0, 'AK60-39': 40.0}
# CubeMars AK80-64 product table gives rotor Km = 0.29 and 64:1.
# 0.75 is an assumed effective torque transfer factor; verify at standstill.
AK80_TRANSFER = 0.75
KM_KNOWN = {'AKE90-8': 0.67372 * 8, 'AK80-64': 0.29 * 64 * AK80_TRANSFER}
# Assumed simultaneous inputs, except GX12 coil (8 W nominal).
AUX_12V_W = 40 + 3 * 9 + 2 + 2 * 1.1 + 2 * 2 + 8
ELECTRONICS_W = AUX_12V_W / 0.88 + 6 * 2 + 29 * 2.5
PACK = dict(S=12, P=4, cell_Ah=5.0, cell_A=60.0)  # cell_A: Molicel P50B class; 25 for Samsung 50S
CHOPPER_V = 51.0         # the power board's brake chopper holds regen under this (V)


def family(motor):
    for k in list(KM_KNOWN) + list(LOSS_AT_RATED):
        if k in motor:
            return k
    raise KeyError(motor)


def km(motor, rated):
    """one motor's Km at the joint (rated: that motor's share of the joint's rated torque)"""
    f = family(motor)
    ratio = float(motor.split('linkage')[1]) if 'linkage' in motor else 1.0
    return KM_KNOWN[f] * ratio if f in KM_KNOWN else rated / math.sqrt(LOSS_AT_RATED[f])


def hang_torques():
    """actuator torque at the two-hook hang keyframe, RMS over the last 0.5 s of a 2 s hold"""
    sys.path.insert(0, str(Path(REAL).resolve().parents[1]))
    from rl.lessons import PAD
    scene = Path(REAL, 'scene.xml').read_text()
    for original, padded in PAD:
        scene = scene.replace(original, padded)
    with tempfile.NamedTemporaryFile(mode='w', suffix='.xml', dir=REAL) as tmp:
        tmp.write(scene)
        tmp.flush()
        m = mujoco.MjModel.from_xml_path(tmp.name)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key('hang_on_rung').id)
    n, acc = int(2.0 / m.opt.timestep), []
    for i in range(n):
        mujoco.mj_step(m, d)
        if i > n * 3 // 4:
            acc.append(d.actuator_force.copy())
    return {m.actuator(i).name[4:]: f for i, f in enumerate(np.sqrt(np.mean(np.square(acc), axis=0)))}


def simultaneous_holds(actuators, samples=25000):
    """Gravity in equilibrium about the seated hook point. No wall or second support.
    Each trial uses all joints in ONE sampled pose. Stowed legs, passive latch
    held at -30 degrees. Reject loads exceeding a modeled joint peak.
    """
    m = mujoco.MjModel.from_xml_path(os.path.join(REAL, 'scene.xml'))
    d = mujoco.MjData(m)
    names = list(actuators)
    joints = [m.joint(name) for name in names]
    qadr = [j.qposadr[0] for j in joints]
    dofs = [j.dofadr[0] for j in joints]
    low, high = np.array([j.range for j in joints]).T.copy()
    for i, name in enumerate(names):
        if name.startswith(('hip_', 'knee_', 'ankle_')):
            low[i] = high[i] = np.deg2rad(30 if name.startswith('hip_') and name.endswith('pitch') else 0)
        elif name.startswith('elbow'):
            low[i], high[i] = np.deg2rad([-90, 0])
        elif name.startswith('shoulder') and name.endswith('flexion'):
            low[i], high[i] = np.deg2rad([-170, -70])
        elif name.endswith('abduction'):
            low[i], high[i] = max(low[i], -np.pi/4), min(high[i], np.pi/4)
        elif name.startswith('finger'):
            low[i] = high[i] = np.deg2rad(-30)
    body = m.body('base_link').id
    mass = m.body_subtreemass[body]
    gcom, hand = np.zeros((3,m.nv)), np.zeros((3,m.nv))
    coeff = []
    for name, v in actuators.items():
        count = 2 if name.startswith('ankle') else 1
        coeff.append(1 / (count * km(v['motor'], v['rated_Nm']/count)**2))
    peak = np.array([v['peak_Nm'] for v in actuators.values()])
    rng = np.random.default_rng(0)
    best = {side: 0.0 for side in 'LR'}
    kept = {side: 0 for side in 'LR'}
    for _ in range(samples):
        d.qpos[qadr] = rng.uniform(low, high)
        mujoco.mj_kinematics(m,d)
        mujoco.mj_comPos(m,d)
        mujoco.mj_jacSubtreeCom(m,d,gcom,body)
        for side in best:
            h = m.body('hook_'+side).id
            point = d.xpos[h] + d.xmat[h].reshape(3,3) @ [0.021,0,-0.098]
            delta = d.subtree_com[body] - point
            force = mass * 9.81 * delta / np.linalg.norm(delta)
            mujoco.mj_jac(m,d,hand,None,point,h)
            torque = force @ (gcom-hand)[:,dofs]
            if np.all(np.abs(torque) <= peak):
                kept[side] += 1
                best[side] = max(best[side], float(np.square(torque) @ coeff))
    return best, kept


def main():
    model = json.loads(Path(REAL, '_actuators.json').read_text())
    envelope = json.loads(Path(REAL, 't_env.json').read_text())
    if abs(model['total_mass'] - envelope['mass']) > 0.002:
        raise ValueError("Regenerate the climbing envelope for the current CAD mass")
    a, env = model['actuators'], envelope['joints']
    tau = hang_torques()
    full, nom, empty = PACK['S'] * 4.2, PACK['S'] * 3.6, PACK['S'] * 3.0
    print(f"pack {PACK['S']}S{PACK['P']}P: full {full:.1f} V, nominal {nom:.1f}, empty {empty:.1f}")
    top = max(full, CHOPPER_V)                       # what the bus reaches: full charge, or regen at the clamp
    print(f"  bus top {top:.1f} V (full charge {full:.1f}, brake chopper {CHOPPER_V:.1f})")
    for k, v in VMAX.items():
        print(f"  {k:8s} driver max {v or '??'} V -> " +
              ('not verified for this drive revision' if v is None else
               (f'OK, {v - top:.1f} V margin' if top < v else f'OVER by {top - v:.1f} V')))
    assert all(v is None or top < v for v in VMAX.values()), "a driver's bus limit is under the bus top"
    print(f"\n{'joint':24s}{'motor':30s}{'hang N.m':>9s}{'W':>7s}{'1-hook N.m':>11s}{'x rated':>8s}{'W':>7s}")
    hang_w = 0.0
    arm_w = {'L': 0.0, 'R': 0.0}
    for j, v in a.items():
        n = 2 if 'ankle' in j else 1                      # two AKE90-8 share an ankle joint's torque
        k = km(v['motor'], v['rated_Nm'] / n)
        w = n * (tau[j] / n / k) ** 2
        need = env[j]['need']
        w1 = n * (need / n / k) ** 2
        hang_w += w
        for side in arm_w:
            if side in j.split('_') and not j.startswith(('hip', 'knee', 'ankle')):
                arm_w[side] += w1
        print(f"{j:24s}{v['motor']:30s}{tau[j]:9.1f}{w:7.0f}{need:11.0f}{need / v['rated_Nm']:8.2f}{w1:7.0f}")
    hang_total = hang_w + ELECTRONICS_W
    wh = PACK['S'] * 3.6 * PACK['P'] * PACK['cell_Ah'] * 0.8       # 80 % usable
    print(f"\ntwo-hook hang: motors {hang_w:.0f} W + electronics {ELECTRONICS_W:.0f} W = {hang_total:.0f} W"
          f" -> {hang_total / nom:.1f} A at {nom:.0f} V, {wh / hang_total * 60:.0f} min on {wh:.0f} Wh usable")
    print(f"12 V auxiliary load {AUX_12V_W:.1f} W; estimated electronics at pack {ELECTRONICS_W:.1f} W")
    for side, watts in arm_w.items():
        print(f"{side} arm sum of independent static maxima: {watts:.0f} W copper; "
              f"{watts / empty:.1f} A equivalent at {empty:.0f} V; "
              f"{(watts + ELECTRONICS_W) / empty:.1f} A including auxiliaries (other joints excluded)")
    sampled, kept = simultaneous_holds(a)
    for side in sampled:
        print(f"{side} support, simultaneous static all joints, {kept[side]}/25000 within modeled peaks: "
              f"{(sampled[side]+ELECTRONICS_W)/empty:.1f} A at {empty:.0f} V (sample maximum)")
    print(f"cell datasheet arithmetic, before pack derating: {PACK['P'] * PACK['cell_A']:.0f} A ({PACK['cell_A']:.0f} A cells x {PACK['P']}P)")


if __name__ == '__main__':
    main()
