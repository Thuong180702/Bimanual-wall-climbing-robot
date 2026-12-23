"""The reference climbs of rl.rsi: found by search, or recorded from a trained policy.

    python -m rl.plan search f4r20 --seed 0 --iters 80 --workers 6   # -> out/plan/f4r20_s0.pkl
    python -m rl.plan fixture out/plan/f4r20_s0.pkl climb_f4_r20     # -> rl/fixtures/climb_f4_r20.npz
    python -m rl.plan mirror climb_f9_g60 climb_f9m_g60              # a found climb, y -> -y
    python -m rl.plan record out/gpu8 5 0.30 1 climb_f5_d30          # a policy's own climb (taught)

SEARCH: a motion found phase by phase on its wall (rl.rsi.ref_wall) on the simplified robot
MJX trains, in C MuJoCo, by the cross-entropy method over joint-setpoint keyframes moved at
most ACT_SCALE a control step -- a policy's own speed limit. One hand moves a phase: 'over'
lifts it and puts its throat PRE above a band of a rung, its finger opening; 'seat' brings
it down onto that rung, finger shut, holding; 'slide' carries a loaded hook along its rung
while the other hand is free (a swing's). The other hand keeps its hold throughout, and the
left hook stays at least SEP ahead of the right along the wall. Each phase ends with a hold,
so a posture that only passes through its target does not count. Options:

    --hill W    weight on how far the live potential (what K_REACH pays) climbs above its
                lowest so far, past HILL_TOL: without it every family-3 climb began with a
                swing up a 0.4-2.4 m hill of it, which a policy never learns from its starts
    --turn W    on a rung behind the start row a hook holds only turned round, its tip toward
                the back wall: weight on its x axis past -TURN_X (family 8)
    --init P    warm start: each phase searched near that chain's phase (a climb raised a
                row, or carried to the next gap)
    --start P   carry on from that chain's end (a climb found in parts)
    --ik i:F    phase i's keyframes on the way to the pose in F (a 6-number base, then the
                joints in rl.estimator.JOINTS' order), found by least squares (`ik`)
    --pose      each 'over' phase with no --init or --ik of its own starts on the way to a still
                one-hand hang with its throat over the rung, found by least squares (`_pose`), by
                a point on the side the hook goes on from; a hook on the rung's wrong side fails.
                The real robot hangs free, a wall 2.5 m off: from the hang itself f3r20's phase
                0 stood at 0.29 after 20 iterations, from that pose it was solved at the 20th
                A phase solved with an arm leaning on the body is searched once more, the
                leaning priced (LEAN)
    --noise S   each candidate judged by its mean over --draws runs with the policy's noise S
                on every setpoint move, the keyframes still tracked, each phase begun where the
                ones before it ended noisy: gpu14's lesson-8 climbs, found noise-free, held 22-32
                of 40 such runs, and the policy learnt them no further than ~50 % (2026-10-24)

FIXTURE: a chain as rl.rsi reads a found climb, its first setpoints and one row of them a
control step. MIRROR: a found climb y -> -y -- the simplified robot is its own mirror image
(forward kinematics exact), so it is the climb on the mirrored wall; a swing does not
survive it (mirrored, 0.90 fell), and each way round of those was searched. RECORD: a trained
policy's climb on its wall from the hang, recorded in MJX, the fastest of its deterministic
episodes kept; what rl.rsi clones on it is the policy's mean action at each state, not the
sampled step. With --hide-below, the rungs below both hands are out of its observation (gpu7
climbed one row 24/24 and two 0/24, the start row in its view; without it, 8-11/16).

Where each fixture in rl/fixtures came from (seeds, warm starts) is listed in PROVENANCE.
"""
import argparse, os, pickle, sys, time
import numpy as np, mujoco
from . import FIXTURES

HERE = os.path.dirname(os.path.abspath(__file__))
from . import ROBOT
from .lessons import fam
OUT = os.path.join(os.path.dirname(HERE), 'out', 'plan' if ROBOT == 'v2' else f'plan_{ROBOT}')   # a robot's own chains
PRE, SUB = 0.045, 20          # m the throat goes over a rung before seating; substeps a control step
LEAN = 0.05              # what a whole phase with an arm leaning on the robot's own body costs (--pose):
                         # f6r30 swung with the forearm on the lidar cage, and there the full robot
                         # parted from the simplified one and fell. Allowed, never preferred
HILL_TOL = 0.01
TURN_X = 0.7
WEB_X = 0.021                 # m a seated rung's axis lies from the hook's own axis, toward its open side: web 6 mm + R
OPEN, SHUT = 0.349, np.radians(-25)
S = 0.0375                    # rl.walls.SEAT: a goal's closest to a rung end
from .walls import HY            # |y| of each hook at the hang: v2's 0.157, the real robot's 0.208

# phase: (hand, rung slot, y band lo, hi, mode, T s, keyframes, hold s[, keep the order])
def _step(rung, L=(0.10, 0.25), R=(-0.25, -0.05), over=(5.0, 5), last=(5.0, 5), seat=2.0):
    """both hands onto a full row straight above, below or behind the hang, left first"""
    return [('L', rung, *L, 'over', *over, 0.5), ('L', rung, *L, 'seat', seat, 2, 0.8),
            ('R', rung, *R, 'over', *last, 0.5), ('R', rung, *R, 'seat', seat, 2, 0.8)]


def _f6():
    """onto one tier of two short rungs (rl.rsi.ref_wall(6)), a climber's order: L up onto the
    tier, R on to the start row's end, R up behind L, L across the gap. The real robot, on L alone
    under the tier, takes R straight up: its seat at the row's end came out 0.105, 48 mm of live
    hill (f6r30, 2026-12-22)"""
    p = [('L', 'rung_g0', 0.27, 0.3375, 'over', 2.0, 2, 0.4), ('L', 'rung_g0', 0.27, 0.3375, 'seat', 1.5, 2, 0.6),
            ('R', 'rung_g0', 0.08, 0.15, 'over', 2.0, 2, 0.4), ('R', 'rung_g0', 0.08, 0.15, 'seat', 1.5, 2, 0.6),
            ('L', 'rung_g1', 0.74, 0.8375, 'over', 6.0, 6, 0.5), ('L', 'rung_g1', 0.74, 0.8375, 'seat', 2.0, 2, 0.8),
            ('R', 'rung_g0', 0.22, 0.3375, 'over', 2.5, 3, 0.4), ('R', 'rung_g0', 0.22, 0.3375, 'seat', 1.5, 2, 0.6),
            ('R', 'rung_g1', 0.53, 0.59, 'over', 5.0, 5, 0.5), ('R', 'rung_g1', 0.53, 0.59, 'seat', 2.0, 2, 0.8),
            ('L', 'rung_g2', 1.16, 1.43, 'over', 5.0, 5, 0.5), ('L', 'rung_g2', 1.16, 1.43, 'seat', 2.0, 2, 0.8)]
    return p if ROBOT == 'v2' else p[:6] + p[8:]


def _f9(gap):
    """across one gap statically (rl.rsi.ref_wall(9)): L to the row's end, R behind it, L across,
    R to the row's end, L on along the far rung to make room, R across behind it, L to its goal"""
    e = HY + 0.21
    y0 = e + gap
    yL = y0 + S + 0.03 + 0.31 + 2 * (HY - 0.157)       # the hooks' own spacing
    return [('L', 'rung_g0', e - 0.10, e - S, 'over', 2.0, 2, 0.4), ('L', 'rung_g0', e - 0.10, e - S, 'seat', 1.5, 2, 0.6),
            ('R', 'rung_g0', e - 0.25, e - S - 0.12, 'over', 2.0, 2, 0.4),
            ('R', 'rung_g0', e - 0.25, e - S - 0.12, 'seat', 1.5, 2, 0.6),
            ('L', 'rung_g1', y0 + S, y0 + 0.13, 'over', 6.0, 6, 0.5), ('L', 'rung_g1', y0 + S, y0 + 0.13, 'seat', 2.0, 2, 0.8),
            ('R', 'rung_g0', e - 0.10, e - S, 'over', 2.5, 3, 0.4), ('R', 'rung_g0', e - 0.10, e - S, 'seat', 1.5, 2, 0.6),
            ('L', 'rung_g1', y0 + S + 0.13, y0 + 0.22, 'over', 4.0, 4, 0.5),
            ('L', 'rung_g1', y0 + S + 0.13, y0 + 0.22, 'seat', 2.0, 2, 0.8),
            ('R', 'rung_g1', y0 + S, y0 + 0.08, 'over', 5.0, 5, 0.5), ('R', 'rung_g1', y0 + S, y0 + 0.08, 'seat', 2.0, 2, 0.8),
            ('L', 'rung_g1', yL - 0.06, yL + 0.04, 'over', 3.0, 3, 0.4), ('L', 'rung_g1', yL - 0.06, yL + 0.04, 'seat', 1.5, 2, 0.6)]


def _f9s(gap):
    """across a gap past the static reach by lesson 9's swing: L from the row's end swung across,
    R let go and the loaded L carried on along the far rung by the swing, R across behind it, L on"""
    e = HY + 0.21
    y0 = e + gap
    yL = y0 + S + 0.03 + 0.31 + 2 * (HY - 0.157)       # the hooks' own spacing
    return [('L', 'rung_g0', e - 0.077, e - S, 'over', 2.0, 2, 0.4), ('L', 'rung_g0', e - 0.077, e - S, 'seat', 1.5, 2, 0.6),
            ('R', 'rung_g0', e - 0.19, e - 0.15, 'over', 2.0, 2, 0.4), ('R', 'rung_g0', e - 0.19, e - 0.15, 'seat', 1.5, 2, 0.6),
            ('L', 'rung_g1', y0 + S, y0 + 0.45, 'over', 8.0, 8, 0.5), ('L', 'rung_g1', y0 + S, y0 + 0.45, 'seat', 2.0, 2, 0.8),
            ('L', 'rung_g1', y0 + 0.18, y0 + 0.37, 'slide', 5.0, 5, 0.5),
            ('R', 'rung_g1', y0 + S, y0 + 0.21, 'over', 5.0, 5, 0.5), ('R', 'rung_g1', y0 + S, y0 + 0.21, 'seat', 2.0, 2, 0.8),
            ('L', 'rung_g1', yL - 0.10, yL + 0.07, 'over', 2.0, 2, 0.4), ('L', 'rung_g1', yL - 0.10, yL + 0.07, 'seat', 1.5, 2, 0.8)]


def _f9t(gap):
    """_f9s carried on from its first four phases (both hooks on the row, R 0.15 m behind its end):
    R slid on, loaded, to the row's end while L is free, then L swung across. _f9s's catch at 0.90
    landed 0.5 mm inside the far rung's seat, 1.09 m hook to hook: MJX lost it from most starts.
    From the end R gives back the 0.11 m, so the catch is asked 0.10 m inside. The swing and the
    catch are one phase judged on the hold: 'over' asked the hook to hang 45 mm above the far rung
    for 0.5 s at the swing's end, and from there 3 searches of 4 could not seat it"""
    e = HY + 0.21
    y0 = e + gap
    yL = y0 + S + 0.03 + 0.31 + 2 * (HY - 0.157)       # the hooks' own spacing
    return [('R', 'rung_g0', e - 0.077, e - S, 'slide', 5.0, 5, 0.5, False),
            ('L', 'rung_g1', y0 + 0.10, y0 + 0.45, 'seat', 10.0, 10, 0.8),
            ('L', 'rung_g1', y0 + 0.18, y0 + 0.37, 'slide', 5.0, 5, 0.5),
            ('R', 'rung_g1', y0 + S, y0 + 0.21, 'over', 5.0, 5, 0.5), ('R', 'rung_g1', y0 + S, y0 + 0.21, 'seat', 2.0, 2, 0.8),
            ('L', 'rung_g1', yL - 0.10, yL + 0.07, 'over', 2.0, 2, 0.4), ('L', 'rung_g1', yL - 0.10, yL + 0.07, 'seat', 1.5, 2, 0.8)]


def mirrored(phases):
    """phases the other way round: the hands swapped, each band turned over"""
    return [('R' if p[0] == 'L' else 'L', p[1], -p[3], -p[2]) + tuple(p[4:]) for p in phases]


# name -> (family, height, side, rows, phases): the wall is rl.rsi.ref_wall(family, height, side, rows).
# The names keep the paper's (v2's) family numbers -- f3r20 climbs up on every robot -- the family
# itself is this robot's (rl.lessons.fam)
PLANS = {}
for h in (0.20, 0.25, 0.30):
    PLANS[f'f3r{round(h * 100)}'] = (fam(3), h, 1, 1, _step('rung_g1'))
for h in (0.20, 0.30, 0.40):                     # down: the hook comes over the lower row from above
    PLANS[f'f4r{round(h * 100)}'] = (fam(4), h, 1, 1, _step('rung_g1'))
PLANS['f4x2r40'] = (fam(4), 0.40, 1, 2, _step('rung_g1') + _step('rung_g2'))
# the climbs v2 had from its policies (taught, rl.rsi): searched on a robot with none of its own yet
for h in (0.20, 0.25, 0.35, 0.40):                # two rows up, one after the other
    PLANS[f'f3x2r{round(h * 100)}'] = (fam(3), h, 1, 2, _step('rung_g1') + _step('rung_g2'))
PLANS['f5d30'] = (fam(5), 0.30, 1, 1, _f9(0.10))       # a step 0.10 m on and 0.30 m down: _f9's moves
PLANS['f5md30'] = (fam(5), 0.30, -1, 1, mirrored(_f9(0.10)))
for h in (0.30, 0.40):
    PLANS[f'f6r{round(h * 100)}'] = (fam(6), h, 1, 1, _f6())
    PLANS[f'f6mr{round(h * 100)}'] = (fam(6), h, -1, 1, mirrored(_f6()))
for b in (0.35, 0.50, 0.55, 0.60, 0.70):
    PLANS[f'f8b{round(b * 100)}'] = (fam(8), b, 1, 1, _step('rung_g1', L=(0.08, 0.25), over=(6.0, 6), last=(6.0, 6)))
    # the same keyframes in two thirds of the time (--init f8b..): at gamma 0.995 the 17.4 s climb from
    # the hang was worth +0.44 discounted, less than reaching the back rung with L and hanging there
    # to the timeout (+0.6..1.7), so gpu14 never took 0.55 from the hang in 900M steps
    PLANS[f'f8fb{round(b * 100)}'] = (fam(8), b, 1, 1, _step('rung_g1', L=(0.08, 0.25), over=(3.5, 6), last=(4.0, 6),
                                                        seat=1.5))
for g in (0.55, 0.60):
    PLANS[f'f9g{round(g * 100)}'] = (fam(9), g, 1, 1, _f9(g))
    PLANS[f'f9mg{round(g * 100)}'] = (fam(9), g, -1, 1, mirrored(_f9(g)))
for g in (0.70, 0.80, 0.90):
    PLANS[f'f9sg{round(g * 100)}'] = (fam(9), g, 1, 1, _f9s(g))
    PLANS[f'f9msg{round(g * 100)}'] = (fam(9), g, -1, 1, mirrored(_f9s(g)))
PLANS['f9tg90'] = (fam(9), 0.90, 1, 1, _f9t(0.90))            # --start: f9sg90's first four phases
PLANS['f9mtg90'] = (fam(9), 0.90, -1, 1, mirrored(_f9t(0.90)))
PLANS = {k: v for k, v in PLANS.items() if v[0] is not None}   # a robot's own lessons only

# rl/fixtures/<file>.npz <- how it was made (searches on the robot as of 2026-10; their chains in
# out/climb_demo/ on the machine that ran them)
PROVENANCE = {
    # lesson 3's three searched again on the robot of 2026-11-11 (the pelvis drawn for legs, the
    # chest's bay: the old ones were released at the upper row's seat); seed 142 left phase 0 at 0.128
    'climb_f3_s20': "search f3r20 --hill 2, seed 42", 'climb_f3_s25': "search f3r25 --hill 2 --iters 250 --init f3r20_s42, seed 43",
    'climb_f3_s30': "search f3r30 --hill 2 --iters 250 --init f3r25_s43, seed 48 of 47-48",
    # every taught climb recorded again from the same teacher on 2026-11-11: the old rows put
    # the pelvis drawn for legs 20-77 mm into the wall
    'climb_f3x2_s20': "record gpu7 (173M) --hide-below", 'climb_f3x2_s25': "record gpu7 (173M) --hide-below",
    'climb_f3x2_s35': "record gpu11 (100M)", 'climb_f3x2_s40': "record gpu11 (100M)",
    'climb_f5_d30': "record gpu8 (162M)", 'climb_f5m_d30': "record gpu8 (162M)",
    'climb_f6_r30': "search f6r30", 'climb_f6m_r30': "mirror climb_f6_r30",
    'climb_f6_r40': "search f6r40 --hill 2 --init f6r40_s81 (its own chain, out/climb_demo/, before "
                    "the pelvis was drawn for legs on 2026-11-11), seed 182",
    'climb_f6m_r40': "mirror climb_f6_r40",
    'climb_f7_s60': "record gpu10 (215M)", 'climb_f7m_s60': "record gpu10 (215M)",
    'climb_f8_b35': "search f8b35 --turn 2 --ik 4:<least squares, the left hook over the back rung turned round>",
    # each searched again under the policy's noise from the faster one before it (seed s - 100: --init
    # f8b{b} there, f8b60 found --ik as 0.35 and f8b50/55/70 --init f8b60). Tracked with noise 0.2 in C
    # they finish 60/60 (0.70: 59/60) against 26-55/60 before (2026-10-24)
    **{f'climb_f8_b{b}': f"search f8fb{b} --turn 2 --hill 2 --init f8fb{b}_s{s - 100} --noise 0.2 --draws 8 "
                         f"--iters 40, seed {s}" for b, s in ((50, 161), (55, 161), (60, 161), (70, 163))},
    'climb_f9_g55': "search f9g55", 'climb_f9m_g55': "search f9mg55",
    'climb_f9_g60': "search f9g60", 'climb_f9m_g60': "mirror climb_f9_g60",
    **{f'climb_f9{m}_g{g}': f"search f9{m}sg{g} --init lesson 9's swing on the full robot (the other way: "
                            f"its mirror), no hill weight" for g in (70, 80) for m in ('', 'm')},
    'climb_f9_g90': "search f9tg90 --start <climb_f9_g90's first 4 phases> --init <f9tg90 with 'over' + 'seat'>, "
                    "seed 42 of 3 (MJX open loop from every other start 94/94; the old 15 of 32 a second apart)",
    'climb_f9m_g90': "search f9mtg90 --start <climb_f9m_g90's first 4 phases> --init <climb_f9_g90 mirrored>, "
                     "seed 55 of 3 (93/93; the old failed from every start before its catch)",
    'climb_f4_r20': "search f4r20 --hill 2, seed 0",
    'climb_f4_r30': "search f4r30 --hill 2 --init f4r30_s1 (its own chain before the waist dropped "
                    "0.10 m on 2026-11-11, on which it fell), seed 101",
    'climb_f4_r40': "search f4r40 --hill 2 --init f4r30, seed 2",
    'climb_f4x2_r40': "search f4x2r40 --hill 2 --init f4r40, seed 3",
}


# --- the search -------------------------------------------------------------------
G = {}


def task(plan):
    """a ClimbTask on the plan's wall, the simplified robot, at its secured hang"""
    from .climb_task import ClimbTask
    from .mjx_scene import c_scene
    from .rsi import ref_wall
    f, h, side, rows, _ = PLANS[plan]
    xml, spec = c_scene(dict(ref_wall(f, h, side, rows), timeout=90.0))
    try:
        t = ClimbTask(spec=spec, xml=xml, visual=False)
    finally:
        os.remove(xml)
    t.reset()
    return t


def _init(plan, opts):
    from .estimator import JOINTS
    t = task(plan)
    G.update(t=t, m=t.env.model, d=t.env.data, phases=PLANS[plan][4], opts=opts,
             FL=JOINTS.index('finger_L'), FR=JOINTS.index('finger_R'),
             # the arms and the waist (v2's 17 drives but the fingers); a robot's legs stay at the
             # keyframe's STOW (plan D5: the policy learns what they add)
             MOV=[i for i, n in enumerate(JOINTS[:17]) if not n.startswith('finger')])


def _state():
    m, d = G['m'], G['d']
    st = np.zeros(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_INTEGRATION))
    mujoco.mj_getState(m, d, st, mujoco.mjtState.mjSTATE_INTEGRATION)
    return st


def _band(y, lo, hi):
    return max(0.0, lo - y, y - hi)


def _objective(i):
    hand, rung, lo, hi, mode = G['phases'][i][:5]
    order = G['phases'][i][8] if len(G['phases'][i]) > 8 else True
    t, d, o = G['t'], G['d'], G['opts']
    P = {s: t._throat_true(s) for s in 'LR'}
    p, z = P[hand], t.segs[rung][0][2]
    v = float(np.linalg.norm(d.qvel[:3]))
    f = _band(p[1], lo, hi) + (_band(P['L'][1] - P['R'][1], o['sep'], 9.0) if order else 0.0)
    anchor = 'R' if hand == 'L' else 'L'          # the holding hook keeps its place
    drift = 2.0 * max(0.0, float(np.linalg.norm(P[anchor] - G['anchor0'])) - 0.02)
    xr = t.segs[rung][0][0]                       # the rung's own distance from the wall
    if o['turn'] and xr < 0.3:                    # a rung behind the start row: turned round
        f += o['turn'] * max(0.0, float(d.xmat[t.env.hook[hand]].reshape(3, 3)[0, 0]) + TURN_X)
    # --pose: the rung on the hook's open side. `_holding` reads force: f3r20's first chain "seated" a hook
    # pushing on the rung with the back of its web, 46 mm off, both hands "holding" (2026-12-22)
    b, wrong = t.env.hook[hand], 0.0
    if o.get('pose'):
        side = float((np.array([xr, d.xpos[b][1], z]) - d.xpos[b]) @ d.xmat[b].reshape(3, 3)[:, 0])
        wrong = 3.0 * max(0.0, WEB_X - side) + (0.1 if side < WEB_X - 0.01 else 0.0)
        wrong += _band(p[1], lo + 0.01, hi - 0.01) - _band(p[1], lo, hi)     # 1 cm clear of a rung's last seat
        # ...and the holding hand a hold as ClimbTask counts it: f6r30's slid 20 mm past its rung's
        # end under the robot and fell from it on the full one
        wrong += 0.0 if t._holding()['LR'.index(anchor)] else 0.1
    if mode == 'over':
        if o.get('pose') and t._contact(hand)[0] > 0.0:           # over it, not against it
            wrong += 0.1
        return float(np.hypot(p[0] - xr, p[2] - (z + PRE))) + f + wrong + drift + 0.1 * v
    f += wrong
    ok = t._holding()['LR'.index(hand)] and rung in t._contact(hand)[1]
    return float(np.hypot(p[0] - xr, p[2] - z)) + f + (0.0 if mode == 'slide' else drift) + \
        (0.0 if ok else 0.3) + 0.2 * v


def _leans(m, d):
    """is an arm against the robot's own body (rl.mjx_scene.ARM_SELF)? v2 has no such pairs"""
    if 'own' not in G:
        has = lambda *tags: np.array([any(t in m.geom(g).name for t in tags) for g in range(m.ngeom)])
        G['own'], G['fit'] = has(':self', ':guard', ':legcap'), has(':self')
    a, b = d.contact.geom[:, 0], d.contact.geom[:, 1]
    return bool((G['own'][a] & G['own'][b] & (G['fit'][a] | G['fit'][b])).any())


def rollout(theta, job, record=False, seed=None):
    """one phase from `start`; with `seed`, every control step's setpoint move is given the
    policy's noise (--noise, of an action in [-1, 1]) and the keyframes still tracked"""
    from .climb_task import ACT_SCALE
    i, start, ctrl0, cmin = job[:4]
    price = LEAN if job[5:] else 0.0
    rng = None if seed is None else np.random.default_rng(seed)
    hand, _, _, _, mode, T, K, hold = G['phases'][i][:8]
    anchor = hand if mode == 'slide' else ('R' if hand == 'L' else 'L')
    t, m, d, MOV = G['t'], G['m'], G['d'], G['MOV']
    mujoco.mj_setState(m, d, start, mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_forward(m, d)
    G['anchor0'] = t._throat_true(anchor).copy()
    ctrl = np.array(ctrl0, float)
    d.ctrl[:] = ctrl
    lo, hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
    keys = np.clip(np.asarray(theta[:K * 15]).reshape(K, 15), lo[MOV], hi[MOV])
    tf = float(np.clip(theta[K * 15], 0.0, 1.0)) * T
    pts = np.vstack([ctrl[MOV].copy(), keys])
    times = np.linspace(0, T, K + 1)
    dt = SUB * m.opt.timestep
    n, nh = int(round(T / dt)), int(round(hold / dt))
    fm, fa = (G['FL'], G['FR']) if hand == 'L' else (G['FR'], G['FL'])
    if mode == 'slide':                        # the free hand is the other one: it opens
        fm, fa = fa, fm
    off, log, hill, lean = 0, [], 0.0, 0
    cmin = min(cmin, float(t._live().sum()))
    for k in range(n + nh):
        tk = (k + 1) * dt
        was = ctrl.copy()
        tgt = np.array([np.interp(min(tk, T), times, pts[:, j]) for j in range(15)])
        ctrl[MOV] += np.clip(tgt - ctrl[MOV], -ACT_SCALE, ACT_SCALE)
        want = (OPEN if tk >= tf else SHUT) if mode in ('over', 'slide') else (SHUT if tk >= tf else ctrl[fm])
        ctrl[fm] += np.clip(want - ctrl[fm], -ACT_SCALE, ACT_SCALE)
        ctrl[fa] += np.clip(SHUT - ctrl[fa], -ACT_SCALE, ACT_SCALE)
        if rng is not None:
            a = (ctrl - was) / ACT_SCALE + G['opts']['noise'] * rng.standard_normal(len(ctrl))
            ctrl = was + ACT_SCALE * np.clip(a, -1.0, 1.0)
        ctrl = np.clip(ctrl, lo, hi)
        if len(t.env.leg_guard.indices):
            for _ in range(SUB):
                d.ctrl[:] = t.env.leg_guard.command(np, d.qpos, ctrl)
                mujoco.mj_step(m, d)
            ctrl = d.ctrl.copy()
        else:
            d.ctrl[:] = ctrl
            mujoco.mj_step(m, d, SUB)
        if record:
            log.append(ctrl.copy())
        if not np.all(np.isfinite(d.qpos)):
            return 50.0, log, ctrl
        off = off + 1 if t._contact(anchor)[0] < 5.0 else 0
        # ...or a leg on a rung or a wall, where ClimbTask ends the episode (rl.legs): the search
        # saw neither, and `_replays` threw the finished climb away
        if off * dt > 0.25 or t.leg_hit():     # the holding hand let go: a fall
            return 20.0 + 10.0 * (n + nh - k) / (n + nh), log, ctrl
        if price or record:
            lean += _leans(m, d)
        if G['opts']['hill'] or record:
            c = float(t._live().sum())
            hill, cmin = max(hill, c - cmin), min(cmin, c)
    G['hill'], G['cmin'], G['lean'] = hill, cmin, lean / (n + nh)
    return _objective(i) + G['opts']['hill'] * max(0.0, hill - HILL_TOL) + price * lean / (n + nh), log, ctrl


def _eval(args):
    """a candidate's objective: noise-free, and with --noise plus the mean over the job's bank of
    phase starts (the previous phases run noisy), each draw its own noise. The noise-free run
    stays in: it is the climb the fixture records, and a 2-iteration test search traded it away"""
    theta, job, it = args
    f = rollout(theta, job)[0]
    if not G['opts']['noise']:
        return f
    i, _, _, cmin, bank = job[:5]
    return f + float(np.mean([rollout(theta, (i, s, c, cmin), seed=it * 1000 + k)[0]
                              for k, (s, c) in enumerate(bank)]))


def cem(job, mean, sigma, iters, pool, pop=120, elite=12, seed=0):
    rng = np.random.default_rng(seed)
    best = (1e9, mean.copy())
    t0, was = time.time(), []
    for it in range(iters):
        X = mean + sigma * rng.standard_normal((pop, len(mean)))
        X[0] = best[1]
        # one iteration's candidates meet the same noise (common random numbers); the best is
        # judged again each iteration on new noise, so a lucky draw does not keep it
        f = np.array(pool.map(_eval, [(x, job, seed * 100_003 + it) for x in X]))
        if G['opts']['noise']:
            best = (f[0], best[1])
        idx = np.argsort(f)[:elite]
        if f[idx[0]] < best[0]:
            best = (float(f[idx[0]]), X[idx[0]].copy())
        mean = 0.3 * mean + 0.7 * X[idx].mean(0)
        sigma = 0.3 * sigma + 0.7 * X[idx].std(0) + 0.01
        if it % 10 == 0 or it == iters - 1:
            print(f"  phase {job[0]} it {it:3d}: best {best[0]:.3f}  elite {f[idx].mean():.3f}  "
                  f"[{time.time() - t0:.0f} s]", flush=True)
        if best[0] < (0.01 if G['opts']['pose'] else 0.004) and it >= 15:     # --pose: 1 cm, a fifth of what solves
            break
        was.append(best[0])            # --pose: solved, and no better by a tenth in 15 iterations
        if G['opts']['pose'] and best[0] < 0.05 and it >= 15 and was[-16] - best[0] < 0.1 * best[0]:
            break
    return best


def _pose(args):
    """--pose: a still one-hand hang from `start` with phase i's throat (dx, dz) from its rung (at `y`,
    or in the phase's band when None), by least squares from `n` postures round `x0` (default: the start's) -> (its worst miss, the base's place and
    turn and the joint targets for MOV): the holding hook where it is, the centre of mass under it, joints
    in range, nothing but the hooks touching"""
    from scipy.optimize import least_squares
    i, start, seed, n, (dx, dz, y), x0 = args
    hand, rung, lo, hi = G['phases'][i][:4]
    order = (G['phases'][i][8] if len(G['phases'][i]) > 8 else True) and y is None
    t, m, d, MOV = G['t'], G['m'], G['d'], G['MOV']
    mujoco.mj_setState(m, d, start, mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_forward(m, d)
    an = 'R' if hand == 'L' else 'L'
    adr = np.array([m.jnt_qposadr[m.actuator_trnid[k, 0]] for k in range(m.nu)])
    q0, p0 = d.qpos.copy(), t._throat_true(an).copy()
    R = lambda s: d.xmat[t.env.hook[s]].reshape(3, 3)
    a0, f0, c = R(an).copy(), R(hand).copy(), t.segs[rung][0]
    hook = np.array(['hook' in m.body(m.geom_bodyid[g]).name for g in range(m.ngeom)])
    lim = m.actuator_ctrlrange[MOV]

    def miss(x):
        d.qpos[:] = q0
        d.qpos[:3] = x[:3]
        a, turn = float(np.linalg.norm(x[3:6])), np.zeros(4)
        mujoco.mju_axisAngle2Quat(turn, x[3:6] / max(a, 1e-9), a)
        mujoco.mju_mulQuat(d.qpos[3:7], turn, q0[3:7])
        d.qpos[adr[MOV]] = x[6:]
        d.qpos[adr[G['FL' if hand == 'L' else 'FR']]] = OPEN
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_collision(m, d)
        P = {s: t._throat_true(s) for s in 'LR'}
        p, h, com, A, F = P[hand], P[an], d.subtree_com[t.env.base], R(an), R(hand)
        deep = sum(max(0.0, 0.004 - x.dist) for x in d.contact if not (hook[x.geom1] or hook[x.geom2]))
        return np.r_[10 * (h - p0), 3 * (A[:, 1] - a0[:, 1]), 10 * (p[0] - c[0] - dx), 10 * (p[2] - c[2] - dz),
                     10 * (_band(p[1], lo + 0.01, hi - 0.01) if y is None else p[1] - y), 2 * (F[1, 1] - f0[1, 1]),
                     max(0.0, 0.8 - F[2, 2] * np.sign(f0[2, 2])), max(0.0, 0.9 - A[2, 2] * np.sign(a0[2, 2])),
                     10 * _band(P['L'][1] - P['R'][1], G['opts']['sep'] + 0.01, 9.0) if order else 0.0,
                     8 * (com[0] - h[0]), 8 * _band(com[1] - h[1], -0.02, 0.02), 20 * deep,
                     0.02 * (x[6:] - near)]

    rng, best = np.random.default_rng(seed), (1e9, None)
    spread = 0.35 if x0 is None else 0.1
    x0 = np.r_[q0[:3], np.zeros(3), q0[adr[MOV]]] if x0 is None else x0
    near = x0[6:].copy()
    lb, ub = np.r_[q0[:3] - 1, -2 * np.ones(3), lim[:, 0] + 0.02], np.r_[q0[:3] + 1, 2 * np.ones(3), lim[:, 1] - 0.02]
    for _ in range(n):
        x = np.clip(x0 + spread * rng.standard_normal(len(x0)) * np.r_[0.3 * np.ones(3), np.ones(len(x0) - 3)],
                    lb + 1e-6, ub - 1e-6)
        x = least_squares(miss, x, bounds=(lb, ub), max_nfev=60).x
        f = float(np.abs(miss(x)[:-len(MOV)]).max()) + (1.0 if t.leg_hit() else 0.0)
        if f < best[0]:
            best = (f, x.copy())
    return best


def search(plan, seed, iters, workers, opts):
    from multiprocessing import Pool
    _init(plan, opts)
    phases = PLANS[plan][4]
    start, ctrl = _state(), G['d'].ctrl.copy()
    chain = dict(plan=plan, start=start.copy(), ctrl0=ctrl.copy(), phases=[])
    done = 0
    if opts['start']:                          # carry on from another chain's end
        prev = pickle.load(open(opts['start'], 'rb'))
        m, d = G['m'], G['d']
        if prev['plan'] == plan:               # this plan's own, stopped partway: from its last solved phase
            prev['phases'] = [ph for ph in prev['phases'] if ph['objective'] <= 0.05]
            done = len(prev['phases'])
        for ph in prev['phases']:
            for c in ph['ctrl_log']:
                for _ in range(SUB):               # as rollout steps it, the legs' interlock included
                    d.ctrl[:] = G['t'].env.leg_guard.command(np, d.qpos, c) if len(G['t'].env.leg_guard.indices) else c
                    mujoco.mj_step(m, d)
        chain['phases'] = list(prev['phases'])
        start, ctrl = _state(), d.ctrl.copy()
    init = pickle.load(open(opts['init'], 'rb')) if opts['init'] else None
    ik = dict(kv.split(':') for kv in opts['ik'].split(',')) if opts['ik'] else {}
    cmin = float(G['t']._live().sum())
    MOV = G['MOV']
    bank = [(start, ctrl.copy())] * opts['draws']      # --noise: where each phase may begin
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{plan}_s{seed}.pkl")
    with Pool(workers, initializer=_init, initargs=(plan, opts)) as pool:
        for i, ph in enumerate(phases):
            if i < done:
                continue
            hand, rung, lo, hi, mode, T, K, hold = ph[:8]
            sig = 0.6 if mode == 'over' else 0.25
            mean = np.concatenate([np.tile(ctrl[MOV], K), [0.3]])
            sigma = np.concatenate([np.full(K * 15, sig), [0.25]])
            warm = init and i < len(init['phases']) and len(init['phases'][i]['theta']) == len(mean)
            q = np.load(ik[str(i)])[6:][MOV] if str(i) in ik else None
            if opts['pose'] and mode == 'over' and q is None and not warm:
                # the hook opens toward +x: it leaves a rung and comes over one on the -x side, and onto a row
                # above from under it. Straight there, f3r20's stopped with the rung behind its web, and
                # f4r20's right one, on its way down, against the rung it had not left (2026-12-22)
                c, p = G['t'].segs[rung][0], G['t']._throat_true(hand)
                via = (-0.08, -0.05 if c[2] > p[2] + 0.1 else PRE, None)
                off = (float(p[0] - c[0]) - 0.08, float(p[2] - c[2]) + 0.01, float(p[1]))
                solve = lambda at, x0: min(pool.map(_pose, [(i, start, seed * 1009 + k, 12, at, x0)
                                                            for k in range(48)], chunksize=1), key=lambda b: b[0])
                miss, x = solve((-0.01, PRE, None), None)
                miss1, x1 = solve(via, x)
                print(f"  phase {i}: a still hang with {hand} over {rung}, off by {miss:.3f}, past the point "
                      f"beside it, off by {miss1:.3f}", flush=True)
                way = [(0.0, ctrl[MOV]), (0.6, x1[6:]), (1.0, x[6:])]
                if K > 3:
                    miss0, x0 = solve(off, np.r_[start[1:4], np.zeros(3), ctrl[MOV]])
                    print(f"  phase {i}: ...and past the point beside the rung it leaves, off by {miss0:.3f}", flush=True)
                    way.insert(1, (0.25, x0[6:]))
                at, qs = np.array([w[0] for w in way]), np.array([w[1] for w in way])
                mean = np.concatenate([*[[np.interp((k + 1) / K, at, q) for q in qs.T] for k in range(K)],
                                       [0.2 if K > 3 else 0.6]])
                sigma = np.concatenate([np.full(K * 15, 0.2), [0.15]])
            if q is not None:                  # on the way to a pose found by least squares
                lo_, hi_ = G['m'].actuator_ctrlrange[MOV, 0], G['m'].actuator_ctrlrange[MOV, 1]
                keys = [ctrl[MOV] + (q - ctrl[MOV]) * (k + 1) / K for k in range(K)]
                mean = np.concatenate([np.clip(np.concatenate(keys), np.tile(lo_, K), np.tile(hi_, K)), [0.6]])
                sigma = np.concatenate([np.full(K * 15, 0.3), [0.15]])
            if warm:
                mean = np.array(init['phases'][i]['theta'], float)          # searched near that phase
                sigma = np.concatenate([np.full(K * 15, 0.5 * sig), [0.15]])
            job = (i, start, ctrl, cmin, bank)
            f, theta = cem(job, mean, sigma, iters, pool, seed=seed + i)
            f2, log, end = rollout(theta, job, record=True)
            if opts['pose'] and f2 <= 0.05 and G['lean'] > 0.0:    # solved: now without leaning on the body.
                # Priced from the start, f6r30's catch stayed at 0.100 for 90 iterations; from the leaning
                # solution it came to 0.024 and followed on the full robot (2026-12-23)
                was = G['lean']
                _, th = cem((*job, True), theta.copy(), np.concatenate([np.full(K * 15, 0.5 * sig), [0.15]]),
                            iters, pool, seed=seed + i)
                f3, log3, end3 = rollout(th, job, record=True)
                print(f"  phase {i}: an arm on the body {was:.0%} of it, then {G['lean']:.0%} "
                      f"(objective {f2:.3f}, then {f3:.3f})", flush=True)
                if f3 <= 0.05:
                    f2, log, end, theta = f3, log3, end3, th
                else:                          # what `_state` below reads is the last rollout's
                    rollout(theta, job, record=True)
            ctrl = end
            cmin0, cmin, hill = cmin, G['cmin'], G['hill']
            start = _state()
            t = G['t']
            print(f"phase {i} {hand} {mode} {rung} [{lo:.3f}, {hi:.3f}]: objective {f2:.3f}; holding "
                  f"{t._holding()}; live hill {hill * 1000:.0f} mm", flush=True)
            if opts['noise']:                  # the next phase's starts: this one run noisy from each
                nxt, solved = [], 0
                for k, (s, c) in enumerate(bank):
                    fk, _, ck = rollout(theta, (i, s, c, cmin0), seed=10_000_019 + 1000 * i + k)
                    solved += fk < 0.05
                    nxt.append((_state(), ck.copy()) if fk < 20.0 else (start, ctrl.copy()))
                bank = nxt
                print(f"  phase {i} under noise {opts['noise']:g}: {solved}/{len(bank)} draws solved", flush=True)
            chain['phases'].append(dict(phase=i, spec=ph, theta=theta, objective=f2, ctrl_log=log, hill=hill))
            pickle.dump(chain, open(path, 'wb'))
            if f2 > 0.05:
                print(f"phase {i} not solved (objective {f2:.3f}); stopping here")
                return None
    print(f"-> {path}")
    return path


# --- fixtures ---------------------------------------------------------------------
def fixture(chain_path, name):
    chain = pickle.load(open(chain_path, 'rb'))
    ctrl = np.concatenate([np.asarray(p['ctrl_log']) for p in chain['phases']])
    os.makedirs(FIXTURES, exist_ok=True)
    out = os.path.join(FIXTURES, name + '.npz')
    np.savez_compressed(out, ctrl0=np.asarray(chain['ctrl0']), ctrl=ctrl, plan=chain['plan'],
                        hill=max(p['hill'] for p in chain['phases']))
    print(f"{chain_path}: {len(chain['phases'])} phases, {len(ctrl)} steps ({len(ctrl) * 0.04:.1f} s) -> {out}")


def mirror_joints(rows):
    """joint rows (rl.estimator.JOINTS' order) y -> -y: each arm's joints the other's, those
    turning about an axis that mirrors onto its own reverse negated"""
    from .estimator import JOINTS
    neg = ('yaw', 'abduction', 'rotation', 'roll', 'deviation')   # about x or z: mirrored to its reverse
    rows = np.asarray(rows, float)
    out = np.empty_like(rows)
    for i, n in enumerate(JOINTS):
        src = n.replace('_L', '_X').replace('_R', '_L').replace('_X', '_R')
        out[..., i] = rows[..., JOINTS.index(src)] * (-1.0 if any(k in n for k in neg) else 1.0)
    return out


def mirror(src, dst):
    z = np.load(os.path.join(FIXTURES, src + '.npz'))
    np.savez_compressed(os.path.join(FIXTURES, dst + '.npz'), ctrl0=mirror_joints(z['ctrl0']),
                        ctrl=mirror_joints(z['ctrl']), plan=str(z['plan']) + ' mirrored', hill=z['hill'])


def record(run, f, h, side, name, rows=1, tries=32, seed=0, hide_below=False):
    """`tries` episodes of `run`'s policy on rl.rsi.ref_wall(f, h, side, rows) from the hang in MJX,
    half its mean and half sampled, every state recorded; the fastest of the mean's successes
    (else of any) saved as rl/fixtures/<name>.npz"""
    import jax
    import jax.numpy as jp
    from stable_baselines3 import PPO
    from . import mjx_task as MT
    from .rsi import ref_wall

    class HideBelow(MT.MjxClimb):
        def _obs(self, T, st, sen, m=None):
            m = self._map(st)
            under = jp.arange(m.rung_valid.shape[0]) < st.hold_idx.min()    # rows below both hands
            return super()._obs(T, st, sen, m._replace(rung_valid=m.rung_valid & ~under))

    model = PPO.load(os.path.join(run, 'model.zip'), device='cpu')
    with open(os.path.join(run, 'vecnorm.pkl'), 'rb') as fh:
        vn = pickle.load(fh)
    lay = dict(ref_wall(f, h, side, rows), probe=None, probe_val=0.0)
    L = len(MT.LESSON_KEYS)
    b = MT.Batch(tries, bank=tries, task=(HideBelow if hide_below else MT.MjxClimb)(tries))
    b.set_bank([lay] * tries)
    b.state, o = b._reset(b.task.tables, jp.asarray(L + np.arange(tries)),
                          jax.random.split(jax.random.PRNGKey(seed), tries))
    o, det = np.asarray(o), np.arange(tries) % 2 == 0
    rec, won, done = {k: [] for k in ('qpos', 'qvel', 'ctrl', 'grabs', 'action', 'target')}, {}, np.zeros(tries, bool)
    for n in range(int(1.01 * lay['timeout'] / 0.04)):
        st = b.state
        mean = model.predict(vn.normalize_obs(o), deterministic=True)[0]
        a = np.where(det[:, None], mean, model.predict(vn.normalize_obs(o), deterministic=False)[0])
        for k, v in (('qpos', st.d.qpos), ('qvel', st.d.qvel), ('ctrl', st.ctrl), ('grabs', st.grabs),
                     ('action', a), ('target', mean)):
            rec[k].append(np.asarray(v))
        o, _, _, te, tr, info = b.step(a)
        o, end = np.asarray(o), np.asarray(te | tr) & ~done
        for i in np.nonzero(end)[0]:
            if MT.REASONS[int(info['reason'][i])] == 'success':
                won[int(i)] = n + 1
        done |= end
        if done.all():
            break
    print(f"record: {len(won)}/{tries} succeed ({sum(i % 2 == 0 for i in won)}/{tries // 2} the mean)")
    if won:
        mine = {i: v for i, v in won.items() if det[i]} or won
        i = min(mine, key=mine.get)
        out = os.path.join(FIXTURES, name + '.npz')
        np.savez_compressed(out, won=won[i], run=run, **{k: np.stack(v)[:won[i], i] for k, v in rec.items()})
        print(f"record: -> {out}, {won[i]} steps ({won[i] * 0.04:.1f} s)")


# --- every climb of rl.rsi.REFS for families 3-6, searched for a robot with none yet --------
# (plan, the chain that warm-starts it, its fixture, (its mirror, the plan searched if the mirror
# fails)). Every search --hill 2: rl.rsi refuses a climb up more than HILL_MAX of live potential.
# Family 7 has no plan (v2's were recorded from a policy): it learns from the hang, then `record`.
CAMPAIGN = [
    ('f3r20', None, 'climb_f3_s20', None), ('f3r25', 'f3r20', 'climb_f3_s25', None),
    ('f3r30', 'f3r25', 'climb_f3_s30', None),
    ('f3x2r20', 'f3r20', 'climb_f3x2_s20', None), ('f3x2r25', 'f3r25', 'climb_f3x2_s25', None),
    ('f3x2r35', None, 'climb_f3x2_s35', None), ('f3x2r40', 'f3x2r35', 'climb_f3x2_s40', None),
    ('f4r20', None, 'climb_f4_r20', None), ('f4r30', 'f4r20', 'climb_f4_r30', None),
    ('f4r40', 'f4r30', 'climb_f4_r40', None), ('f4x2r40', 'f4r40', 'climb_f4x2_r40', None),
    ('f5d30', None, 'climb_f5_d30', ('climb_f5m_d30', 'f5md30')),
    ('f6r30', None, 'climb_f6_r30', ('climb_f6m_r30', 'f6mr30')),
    ('f6r40', 'f6r30', 'climb_f6_r40', ('climb_f6m_r40', 'f6mr40')),
]


def _solved(path):
    """a chain of every phase of its plan, each under the 0.05 the search stops at, newer than the
    robot (a chain from before urdf/real was regenerated is not this robot's)"""
    from . import SCENE
    if not os.path.exists(path) or os.path.getmtime(path) < os.path.getmtime(SCENE):
        return None
    c = pickle.load(open(path, 'rb'))
    ph = c['phases']
    return c if len(ph) == len(PLANS[c['plan']][4]) and max(p['objective'] for p in ph) <= 0.05 else None


def _replays(name, plan):
    """rl/fixtures/<robot>/<name>.npz climbs its wall through ClimbTask.step, as rl.rsi builds it, at a
    positive return -> why not, or None"""
    from .rsi import replay, ref_wall, HILL_MAX
    f, h, side, rows, _ = PLANS[plan]
    path, book = os.path.join(FIXTURES, name + '.npz'), {}
    try:
        _, won, hill = replay(ref_wall(f, h, side, rows), path, book)
        assert book['ret'] > 0, f"a correct climb that earns {book['ret']:+.2f}"
    except AssertionError as e:
        return f"fails on replay: {e}"
    return None if hill <= HILL_MAX else f"climbs {hill * 1000:.0f} mm of live potential (HILL_MAX {HILL_MAX * 1000:.0f})"


def _on_full(name, plan):
    """...and on the full robot, open loop. Preferred, not asked: of v2's eleven searched climbs five
    fall there (f3_s20, all four of family 6), and its policies learnt from them climb both"""
    from .rsi import replay, ref_wall
    f, h, side, rows, _ = PLANS[plan]
    try:
        return bool(replay(ref_wall(f, h, side, rows), os.path.join(FIXTURES, name + '.npz'), robot='full')[1])
    except AssertionError:
        return False


def campaign(seeds, iters, workers, cores, dry=False):
    """CAMPAIGN on `cores`: each plan `seeds` times (--workers each), a plan only once the search
    of the chain it starts from is over; of a plan's solved chains the lowest hill whose fixture replays is
    kept, one the full robot follows too before any other.
    A chain already solved on this robot is not searched again (a stopped campaign carries on).
    Then rl.rsi builds the table. Logs: out/plan_<robot>/<plan>_s<seed>.log"""
    import subprocess, threading
    from concurrent.futures import ThreadPoolExecutor
    # each search's workers: its share of the cores among the plans running (all a plan's seeds), at
    # most `workers`, a divisor of cem's population (no worker idles an iteration); fewer plans run
    # at the end of the chains, so each gets more
    lock, free = threading.Condition(), [cores]
    live = {p for p, after, *_ in CAMPAIGN if after is None}
    div = [k for k in range(1, 121) if 120 % k == 0]
    os.makedirs(OUT, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    say = lambda *a: print(f"[plan all {time.strftime('%F %T')}]", *a, flush=True)
    say(f"{len(CAMPAIGN)} plans x {seeds} seeds, {iters} iterations, on {cores} cores (at most {workers} "
        f"workers a search); chains in {OUT}, fixtures in {FIXTURES}")

    def one(plan, seed, init):
        path = os.path.join(OUT, f"{plan}_s{seed}.pkl")
        if _solved(path):
            return path
        with lock:
            lock.wait_for(lambda: free[0] >= min(2, cores))
            w = max(k for k in div if k <= max(2, min(workers, cores // max(1, len(live) * seeds), free[0])))
            free[0] -= w
        cmd = [sys.executable, '-m', 'rl.plan', 'search', plan, '--seed', str(seed), '--iters', str(iters),
               '--workers', str(w), '--hill', '2', '--pose', *(['--init', init] if init else [])]
        try:
            say(' '.join(cmd[2:]))
            if not dry:
                with open(path[:-4] + '.log', 'w') as log:
                    subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        finally:
            with lock:
                free[0] += w
                lock.notify_all()
        return path if _solved(path) else None

    def running(plan, on):
        with lock:
            (live.add if on else live.discard)(plan)
            lock.notify_all()

    def best(plan, init, name):
        if dry:
            [one(plan, s, init) for s in range(seeds)]
            return os.path.join(OUT, f"{plan}_best.pkl")
        with ThreadPoolExecutor(seeds) as ex:
            paths = [p for p in ex.map(lambda s: one(plan, s, init), range(seeds)) if p]
        ok = []
        for p in sorted(paths, key=lambda p: max(ph['hill'] for ph in _solved(p)['phases'])):
            fixture(p, name)
            why = _replays(name, plan)
            if why is None:
                ok.append(p)
                if _on_full(name, plan):
                    say(f"{name} <- {p}, on the full robot too")
                    return p
            say(f"{p}: {why or 'falls from the full robot'}")
        if ok:                                       # none on both: the lowest hill
            fixture(ok[0], name)
            say(f"{name} <- {ok[0]}")
            return ok[0]
        if os.path.exists(os.path.join(FIXTURES, name + '.npz')):
            os.remove(os.path.join(FIXTURES, name + '.npz'))
        say(f"{name}: none of {plan}'s {seeds} seeds found it ({len(paths)} solved)")
        return None

    fut = {}

    def job(plan, after, name, mir):
        init = fut[after].result() if after else None
        if after and init is None:                   # --pose starts it on its own
            say(f"{name}: {after} found nothing to start from, searched without it")
        running(plan, True)
        try:
            got = best(plan, init, name)
        finally:
            running(plan, False)
        if got and mir and not dry:
            mname, mplan = mir
            mirror(name, mname)
            why = _replays(mname, mplan)
            if why is None:
                say(f"{mname} <- {name} mirrored")
            else:
                say(f"{mname}: the mirror {why}; searching {mplan}")
                running(mplan, True)
                try:
                    best(mplan, None, mname)
                finally:
                    running(mplan, False)
        return got

    with ThreadPoolExecutor(len(CAMPAIGN)) as ex:
        for plan, after, name, mir in CAMPAIGN:      # each after the plan it starts from
            fut[plan] = ex.submit(job, plan, after, name, mir)
        for plan in fut:
            fut[plan].result()
    if dry:
        return
    have = sorted(f[:-4] for f in os.listdir(FIXTURES) if f.startswith('climb_'))
    say(f"{len(have)} climbs: {' '.join(have)}; building rl.rsi's table")
    subprocess.run([sys.executable, '-m', 'rl.rsi'], check=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('all', help="every climb of CAMPAIGN, then rl.rsi's table (a box's CPUs, hours)")
    s.add_argument('--seeds', type=int, default=4)
    s.add_argument('--iters', type=int, default=150)
    s.add_argument('--workers', type=int, default=24, help='at most, a search')
    s.add_argument('--cores', type=int, default=None, help='CPUs to use (default: all this process may run on)')
    s.add_argument('--dry', action='store_true', help='print the searches, run none')
    s = sub.add_parser('search')
    s.add_argument('plan', choices=sorted(PLANS))
    s.add_argument('--seed', type=int, default=0)
    s.add_argument('--iters', type=int, default=80)
    s.add_argument('--workers', type=int, default=max(1, int(0.5 * (os.cpu_count() or 2))))
    s.add_argument('--sep', type=float, default=0.15, help='m the left hook keeps ahead (the task asks 0.12)')
    s.add_argument('--hill', type=float, default=0.0)
    s.add_argument('--turn', type=float, default=0.0)
    s.add_argument('--init', default=None)
    s.add_argument('--start', default=None)
    s.add_argument('--ik', default=None)
    s.add_argument('--noise', type=float, default=0.0,
                   help="the policy's noise on every setpoint move (of an action in [-1, 1]): each "
                        "candidate judged by its mean over --draws noisy runs, each phase begun where "
                        "the phases before it ended noisy")
    s.add_argument('--draws', type=int, default=8)
    s.add_argument('--pose', action='store_true')
    s = sub.add_parser('fixture')
    s.add_argument('chain')
    s.add_argument('name')
    s = sub.add_parser('mirror')
    s.add_argument('src')
    s.add_argument('dst')
    s = sub.add_parser('record')
    s.add_argument('run')
    s.add_argument('family', type=int)
    s.add_argument('height', type=float)
    s.add_argument('side', type=int)
    s.add_argument('name')
    s.add_argument('--rows', type=int, default=1)
    s.add_argument('--hide-below', action='store_true')
    a = ap.parse_args()
    if a.cmd == 'all':
        from . import default_envs
        return campaign(a.seeds, a.iters, a.workers, a.cores or default_envs(), a.dry)
    if a.cmd == 'search':
        ok = search(a.plan, a.seed, a.iters, a.workers,
                    dict(sep=a.sep, hill=a.hill, turn=a.turn, init=a.init, start=a.start, ik=a.ik,
                         noise=a.noise, draws=a.draws, pose=a.pose))
        sys.exit(0 if ok else 1)
    if a.cmd == 'fixture':
        fixture(a.chain, a.name)
    elif a.cmd == 'mirror':
        mirror(a.src, a.dst)
    else:
        record(a.run, a.family, a.height, a.side, a.name, rows=a.rows, hide_below=a.hide_below)


if __name__ == '__main__':
    main()
