# Full robot (real build): locked kinematics and actuators

Status: **LOCKED by the user, 2026-11-25.** Replaces the
actuator choices in `2026-11-24-legs-design.md` for the robot that will be built. The
simulation robot of the paper (v2) is unchanged.

The user's requirements (2026-11-25): climb by hand as v2 does and pull the whole body up;
walk, **run fast, jump** (lowered 2026-11-30: jog at 3.5 m/s, jumps and landings at 1.25 x the jog's peaks), stairs up and down, sit down / stand up, climb onto platforms;
**off-the-shelf actuators only**, **one 48 V battery**, no mass ceiling; after the lock, CAD
in the style of current humanoids (enclosed, tight to the actuators, cooling, cable
routing, a clean look).

## 1. Actuators (all 48 V)

**2026-12-01: the 0.85 redraw (user: "Lock it, redraw").** `cad/tools/optimize_robot.py` closed the whole-robot
mass loop (actuators + bearings + calibrated structure) and found NO converged design at the old 1.44 m size, which
is why every fix had pushed another joint under margin. The robot was redrawn smaller (thigh 300, calf 320, ankle
60: ~1.28 m) with direct drives everywhere. The table below is the drawn state: **urdf/real 107.94 kg** (104.44 drawn
+ 3.5 harness / fasteners; layout C, 2026-12-01). Arm needs = the climbing envelope MEASURED on that model (`check_full.py real_arms`,
worst 1.43x, the wrist deviation); leg needs = Schache 2011 at the Froude-equivalent jog for the 0.68 m leg, at 107.55 kg x 1.05
(estimated, not measured; targets 1.3 arms / 1.25 legs). Layout, sweeps and FEA: section 1.1 at the end of 1.

Chosen by `cad/tools/size_actuators.py` (lightest catalogue actuator per joint meeting
peak, continuous and speed needs, the robot's mass re-solved until it converges),
restricted to ENCOS plus CubeMars where ENCOS has nothing fast enough. Margins are peak
torque over the joint's need at the converged mass.

| Joint (x2) | Actuator | Transmission | Peak / rated N.m (at joint) | Speed rad/s | Need N.m | Margin | kg |
|---|---|---|---|---|---|---|---|
| shoulder flexion | ENCOS EC-A13720-P1-11.4 (2026-12-01; was A10020-P2-24) | direct | 400 / 120 | 14.6 | 267 (env) | 1.50x | 3.11 |
| shoulder abduction | MyActuator RMD-X15-P20-450 (2026-12-01; was A13720), on its barrel's front face | direct | 450 / 145 | ~8.3 | 296 (env) | 1.52x | 3.50 |
| shoulder rotation | ENCOS EC-A13720-P1-11.4 | direct | 400 / 120 | 14.6 | 255 (env) | 1.57x | 3.11 |
| elbow | MyActuator RMD-X15-P20-450 (user ruling 2026-11-26), OUTBOARD of the forearm on an L humerus (layout C, 2026-12-01) | direct | 450 / 145 | ~8.3 at 48 V | 289 (env) | 1.56x | 3.50 |
| forearm roll | CubeMars AK80-64 (2026-12-01; was A10020-P1-12), beside the elbow X15, KD045XP0 bearing round it | direct | 120 / 48 | 7.85 | 78 (env) | 1.55x | 0.85 |
| wrist flexion | CubeMars AKE90-8 | direct (gimbal), RB5013 + 2 torque pins | 170 / 55 | 22.0 | 118 (env) | 1.44x | 1.45 |
| wrist deviation | CubeMars AKE90-8, IN FRONT of the wrist centre, output facing back (2026-12-01, accepted by the user) | direct (gimbal), RB5013 + 2 torque pins | 170 / 55 | 22.0 | 119 (env) | 1.43x | 1.45 |
| finger | CubeMars AK60-39 + holding ratchet | direct | 72 / 24 | 10.3 | 48 | 1.51x | 0.75 |
| hip yaw | ENCOS EC-A8112-P1-18, axis 40 mm behind the hip centre | direct | 90 / 30 | 16.4 | 49 | 1.84x | 0.86 |
| hip roll | ENCOS EC-A10020-P2-24 cartridge (2026-12-01; was crank-rod-lever 1.4) | direct, RB7013 in front of the output | 330 / 100 | 12.9 | 237 | 1.39x | 2.18 |
| hip pitch | ENCOS EC-A10020-P2-24 cartridge (2026-12-01; was A13720) | direct, RB7013 | 330 / 100 | 12.9 | 181 | 1.83x | 2.18 |
| knee | ENCOS EC-A10020-P2-24 cartridge (2026-12-01; was A13720 + four-bar) | direct, RB7013; the calf straddles it (6905 on a thigh stub outboard) | 330 / 100 | 12.9 | 249 | 1.33x | 2.18 |
| ankle (pitch + roll) | 2 x CubeMars AKE90-8 | two rods, 1.45 / 1.40:1 (drawn 2026-12-01) | 476 / 154 (pitch) | 15.1 | 284 | 1.68x | 2.90 |
| waist yaw (x1) | ENCOS EC-A8112-P1-18 + crossed roller bearing (120 x 150 x 16) taking the tilt (was AK60-39: torque enough, its bearing not the ~120-300 N.m tilt) | direct | 90 / 30 | 16.4 | ~29 (running yaw) | 3.1x | 0.86 + ~0.35 |

Needs: arms = the one-hook hang torques measured on the CAD robot, scaled to the mass, with
a 1.3 target margin. Until 2026-11-26 the need was the worst pose of the whole joint box; by the
user's ruling (2026-11-26) it is the worst pose of the CLIMBING ENVELOPE (urdf/full/t_env.json:
elbow 211 vs 233 N.m on 63.85 kg, flexion 154 vs 184, abduction 164 vs 222, rotation 152 vs 197),
and the controller keeps a hanging arm inside that envelope (software limits). Margins at the
drawn 101.8 kg (2026-11-26): elbow 1.34, shoulder flexion 1.34, abduction 1.53, rotation 1.65,
forearm roll 1.70, finger 1.28, wrist flexion 1.18 / deviation 1.16 (under 1.3), hip pitch
1.33, hip roll 1.30, hip yaw 1.26, knee 1.16, ankle 1.16 (under 1.25). The arm needs are from the
63.85 kg simulation model scaled per kg: re-measure them on a model built from this CAD before
buying actuators; legs = running at 5 m/s (Schache et al. 2011, Table 1) x
1.25 for jumping and landing, hip roll from this robot's own stance model. Sources:
ENCOS joint-module datasheet V3.10 (rated/peak torque, speed, mass, measured load-speed
tables), CubeMars AKE90-8 / AK60-39 parameter sheets.

**Run spec lowered (user ruling 2026-11-30).** With the joint hardware drawn (bearings, steel shafts, split
parts) the CAD is 112.4 kg (108.9 drawn + 3.5 harness / fasteners), and no off-the-shelf 48 V actuator meets the
5 m/s knee or ankle need at speed (the catalogue tops out at the A13720 / X15 class). The legs are now sized for
jogging at 3.50 m/s (Schache et al. 2011, Table 1: hip extension 2.02, knee extension 3.12, ankle plantarflexion
2.94 N.m/kg; hip roll and yaw scaled by the paper's 2.00 / 2.42 abduction and 0.49 / 0.56 rotation ratios) x 1.25
for jumps and landings. Margins at 112.4 kg, actuators unchanged: hip pitch 1.76, hip roll 1.42, hip yaw 1.31,
ankle 1.26, knee 1.27. Knee extension barely changes with speed (3.12 at 3.5, 3.52 at 5.0 m/s), so the knee
four-bar was re-searched (user ruling 2026-11-30): no four-bar on these pivots reaches 1.10 and still turns 135
deg (the near-parallelogram family toggles at the ends; best 1.05), so the knee range is now 0..125 (stow uses
<= 110, stairs / sitting ~100) with crank 78 / lever 92 / 198 deg: >= 1.11 over 15-80 deg, rod <= 10.4 kN over
14-119 (18 kN at the ends, as before), knee sweep 0..125 clear, thigh FEA 246 MPa. Arms (climbing, unchanged): wrist 1.07-1.09,
shoulder flexion 1.10, elbow 1.17, abduction 1.20, finger 1.31, rotation 1.35, forearm roll 1.63 (target 1.3;
the controller keeps a hanging arm inside the climbing envelope).

**urdf/real regenerated (2026-11-30): 112.46 kg** (108.96 drawn + 3.5). One mesh per link (bolted parts merged), parts
inside the shell (bay boards, bearings, pins, nuts, gauge node) and the harness counted as mass only, not drawn;
~215k visual faces, 259 geoms. Stowed hang holds (0.07 mm in 5 s, ~550 N per hook). Measured (check_full
real_arms, legs stowed, one hook): wrist 1.07-1.09, shoulder flexion 1.10-1.12, elbow 1.18-1.22, abduction
1.19-1.22, rotation 1.29-1.35, finger 1.31, forearm roll 1.58-1.61. Two-hook hang (keyframe): every arm drive
<= 35 % of rated except the finger AK60-39 at 24.1 N.m = 100 % of its rated 24 (a long hang heats it). No real-
robot climb reference exists yet (rl.plan f3r20 stopped at phase 0), so motion torques are not measured.

**Finger holding ratchet (2026-11-30).** Hanging, the rung's load opens the hook (opened 30 deg the robot falls), so
the AK60-39 held its full rated torque for the whole hang. Now a steel ratchet sector (r 31..34, 5 deg teeth over the
hook angles finger -55..+10) on the hook's outboard face and a self-energising steel pawl (8 mm pin in a lug of the
hand) let the hook close freely and stop it opening; a push-pull solenoid on the hand (driven by the gauge node)
lifts the pawl to let go. Sim (urdf/real, the pawl as a one-way stop, finger motor OFF): the hang holds, the pawl
carries 26.3 N.m per hook, the motor 0. Tooth load one-handed ~1.7 kN. +0.07 kg per hand. The hook's geometry and
the RL numbers are unchanged; the RL model does not model the pawl (the finger still has its full torque there).

**Audit of what is not yet met (2026-11-30, the CAD at 112.6 kg; mechanics and electrics only).**
- Arm margins under 1.3 (wrist 1.07, shoulder flexion 1.10, elbow 1.18, abduction 1.19): over 20000 poses of the
  climbing envelope, one hook holding the robot, the torque passes peak / 1.3 in 0.1-0.7 % of them (wrist 0.2-0.4,
  flexion 0.7, abduction 0.1, elbow 0) and never the peak; the A13720 abduction bearing's 351 N.m (rated 300) sits
  in the same corner. Ruling: software limit (the controller keeps out of that < 1 % corner), no hardware change.
- Heat: over the 27 reference climbs (v2's poses on this robot) the worst climb's RMS torque is 1.7 x rated
  (abduction), 1.5 (flexion), 1.2-1.3 (elbow, wrist); median climbs are far under rated. One-hand stints last
  8 s median, 36 s worst. Fine for one climb from cold; continuous climbing needs the MCU's I2t to keep one-hand
  stints short (the finger no longer heats: the ratchet holds).
- Elbow: past -107 the forearm's outer side plate meets the humerus flange and the rotation drive (z 239-257 in the
  chest frame); the side plate is 2 mm off the roll drive, so no relief fits. Software limit elbow >= -106 (v2's
  joint range -110 stays in the model; 103 of 22579 reference states are under -106, min -111.6).
- **Ankle foot ball joints: NOT MET.** The foot's roll turns the ball stud (along the foot's y) out of square
  with the rod: tilt = roll - 0.6 deg, so the drawn roll -20..25 needs 24.3 deg and the spec's +-30 28.5; DIN 71802
  allows 15 (form CS) / 18 (form C, no safety clip). No stud direction fixes it (best 28.1), nor ball joints at both
  ends (25.6-28.6). User ruling 2026-11-30: ankle roll +-14 (urdf/real regenerated, 112.61 kg, check_full real
  passes): the studs tilt <= 13.4 deg of the CS form's 15. Rejected: a >= 30 deg joint (none found with data), a
  foot cardan (its swing up to 39 deg, the crank's rod end 11.6 / 16.4 deg).
- FEA: hand with the pawl's 1.8 kN on its new lug 247 MPa (OK); chest with its plates fused (bolted joints taken as
  bonded) 59 MPa, 0.45 mm (the plates-apart model never converged). Fatigue: the criterion already caps the
  running stride at ~0.6 x 260 = 156 MPa, under 7075's ~160 at 5e8 cycles.

**Build-readiness audit and fixes (2026-11-30 evening; user: "check every part before buying", then "add support
bearings, fix everything").** Found and fixed:
- Lower ankle crank: its encoder ring pocket (r 26.5-32.5) broke into the rod-end pin bore (r 32-42) and the solid
  was invalid. Ankle rings now r 25-30 (encoders.ANK_*; AksIM-2 ring size to confirm with RLS).
- Lidar guard clamps: bolt-less blocks (the top saddle on 4 mm of the top plate's edge, the head-hoop feet over its
  cut-out). Redrawn as socket / saddle / sleeve clamps with flanges, M4 bolts and set screws; top-plate cut-out
  x -3..65; FRONT_M4 280 / 320 / 336 / 390 (280 and 320 hold the guard's feet). Ankle cross body rounded.
- Linkage drives over ENCOS's output-bearing rating (aifitlab: A13720 / A10020-P2-24 a 9008 crossed roller, 6.76 kN,
  300 N.m), at the drive's peak torque: hip-roll rod 8.3-13.3 kN on the crank, and ~21 kN on the rear 7006 (the
  lever 54 mm behind the pair); knee rod 5.3-10.4 kN over 14-119 (18 at the ends) on the crank, ~14 kN on the inboard
  6908 (C0 10). Fixed by straddling every rod: hip.roll_support (12 mm plate behind the linkage, 4 posts on the
  rear wall, HK3012 needles round the crank's new stub and the roll shaft's rear journal), thigh.knee_support (12 mm
  plate at y -80..-92 on a lug block milled on the thigh in front of the linkage; HK2512 needles round stubs on the
  crank's and the lever's second cheeks, now whole arms). Shares: drive ~39 % (roll) / ~47 % (knee) of the rod force.
- Ankle: CubeMars publishes no AKE90-8 output-bearing rating (a distributor quotes ~50 kg radial) and the crank put
  4.6 kN on it ~23 mm out. The 10 mm rod also ran 1 mm into the crank arm (|y| <= 45) and cut 5-370 mm3 of it over
  most of the range. Now: rods in the plane |y| 53 (YROD = YFOOT = 53; roll ratio YFOOT/RC 1.43), 12 mm, M10
  ends; each crank a fork (rod end SI 10 E on a 10 mm pin in double shear, outer arm |y| 61.5..67.5, a bridge 32 mm
  from the pin at -90 deg where the rod never runs) with a stub in a 6004 in calf.ankle_support (|y| 69.5..81.5,
  three posts on the calf plate). Swept clear over pitch -50..40 x roll -14..14.
- Foot ball joints: DIN 71802 is a snap-on joint (Ganter: size 16 holds 80 N pull-off) against the rod's 4.6 kN.
  Now a high-misalignment rod end (>= +-20 deg, M10) on an M10 shoulder bolt + spacer into the same boss; the heel
  grooved under each (the old r 12 socket already sat 4 mm into the heel). Stud tilt still 13.4 deg at roll +-14.
- Knee and roll rods: plain eyes on the pins, and the BOM's QA1 M16 / CW-M10 rod ends did not fit the 18 / 10 mm
  fork gaps. Now spherical plain bearings in the eyes: GE 16 E (knee, eye r 22, fork bridges moved to 36 mm from the
  pins) and GE 10 E (roll, eye r 14.5).
Sweeps after the changes: hip roll -20..45, knee 0..125 (with the calf and the ankle supports), hip pitch -110..30 x
knee 0/60/125, ankle range: clear. Hip roll 20..45 at pitch -110 meets the yaw side (the known coupled limit). New
limits beside the other leg (both standing): hip yaw toe-in >= -9 (was >= -15: the knee support's front), hip roll
inward >= -3 (the feet, as before). urdf/real regenerated: **117.95 kg** (+5.3: supports, stubs, forks, bearings),
check_full real passes (stowed hang 0.03 mm in 2 s, pads 603 / 758 N, legs 72 mm from walls); climbing-envelope
margins (real_arms): shoulder flexion 1.00, wrist 1.04, abduction 1.13, rotation 1.22, finger 1.35 (software
corner limit as ruled). Quote STEPs re-exported (cad/STEP/real/quote, 56 files, left side); BOM rebuilt.
NOT fixed: hip pitch bending. The thigh hangs on the A13720's own 9008 (300 N.m); the hip-roll moment crosses it:
~340-430 N.m jogging / landing (walking ~160). No extra bearing fits: any ring round the pitch drive (r >= 95)
meets the knee drive (184 mm away, r 85) and the yaw bearing's cup (z >= 101) at hip roll > 6 deg; an outboard
clevis meets the yaw link's side web over the roll range. Options: confirm ENCOS's peak / static bending rating,
cap the hip-roll moment in software (walk only), or re-lay the hip (knee drive lower, yaw cup / web moved).

### 1.1 The 0.85 redraw (2026-12-01)

- Legs (cad/src/real/hip.py, thigh.py, calf.py, pelvis.py): every A10020-P2-24 is a "cartridge": a flange on its
  front ring (10 x M4 on 116.5) with an RB7013 crossed roller in front of the output and a hub through it onto the
  output (6 x M5 on 50), so the drive's own bearing sees no leg moment. Hip yaw axis 40 mm behind the hip centre (the
  coaxial roll drive behind the hip clears the other leg). Knee straddled: the calf hangs on the knee hub and, on the
  outboard side, on a 6905 over a stub of the thigh. Ankle drives on the calf at z -120 / -228, rods 243 / 156.
  Sweeps clear: one leg toe-out 35, both 20, toe-in >= -20 beside a standing leg, roll inward >= -3; knee 0..125;
  ankle pitch -50..40 x roll +-14.
- Arms (cad/src/real/arm.py): shoulder flexion A13720 (chest top plate 23 mm higher), abduction X15 held by its
  barrel's front face (bracket ring 19 thick); forearm line 18 mm INBOARD of the abduction axis along the elbow
  axis (layout C below), so the AK80-64 roll drive sits beside the elbow X15 (elbow -> roll output 75 mm); wrist centre 107 mm under
  the roll output; the deviation AKE90 in front of the wrist centre with its output facing back (the user accepted
  it sticking out ~110 mm forward, reversing the 2026-11-26 ruling), so the finger axis is 68 mm under the wrist
  (was 97). The hand leaves its bearing backwards (a back plate behind the gimbal's cup), no front web: the hook
  closes to -90 through the front-lower quadrant. Latch turned 90 deg to the finger's back-top.
- **Layout C (locked by the user 2026-12-01, over the flipped elbow A and layout B):** the elbow X15 stands OUTBOARD
  again on the L humerus (output face y 285 facing -y, body to y 354, connector boss to 375; held by its rear face, 12 x
  M5 on 157, on a 12 mm outboard plate), the forearm line 18 mm INBOARD of the abduction axis (y 207; the first redraw
  had 78 and the forearm met the hips standing), the wrist as before (deviation AKE90 in front, finger 68 mm under the
  wrist centre). The flip's mirrored drawing frame (`world()`) is gone: every distal part is drawn where it sits.
  Standing, arm to body: 0 at abduction 0-3 deg (forearm on the thigh), 4.1 mm at 5 (wrist link vs the calf), 20.8 at
  8, 31.0 at 10, so standing needs abduction >= 5. Measured hang needs (N.m/kg): flexion 2.51, abduction 2.75, rotation
  2.31, elbow 2.67 (A, forearm 98 outboard: 2.45 / 2.63 / 2.11 / 2.56). Humerus 1272 g, FEA 248 MPa, deflection 8.7 mm.
  Layout B (deviation centred on the wrist, finger 100 mm forward) was dropped: forearm roll 1.00x, wrist flexion 1.34x
  need. The deviation drive stays IN FRONT of the wrist: behind it, hanging, it would point at the wall.
- Elbow range -100..0 (was v2's -110): at -105 the humerus L meets the wrist link at every roll; past -95 with the
  forearm rolled <= -40 deg (left; mirrored right) the wrist link meets the rotation drive's face: left to the
  simulation's self-collision (upper_arm vs forearm_rot is not excluded). v2's references past -100 not re-counted.
- Arm sweeps (scratchpad sweep, 2026-12-01): elbow -110..0 x roll +-85, roll x elbow, wrist flexion +-25 x
  deviation -30..20 x roll, finger -90..20 x wrist corners: clear apart from the elbow limits above.
- FEA (cad/tools/real_stress.py, peak loads, 260 MPa allowed; multi-solid parts now fused before voxelizing -- a
  compound's touching faces had broken the fill, the chest came out in 4 pieces): yaw link 163, roll yoke 129, thigh
  151, calf 146, foot 105, pelvis 191, chest 53, shoulder bracket 230, upper arm 167, humerus 248 (layout C's outboard L), forearm 126,
  wrist link 104, gimbal 151, hand 82, hook 84 MPa.
- `check_full.py real` passes (layout C: stowed hang 0.11 mm in 2 s, pads 559 / 850 N, legs 94 mm clear). Quote STEPs re-exported
  (cad/STEP/real/quote, 55 files); robot_stand / robot_hang.step re-exported WITHOUT the harness, whose routes
  (cad/src/real/harness.py) predate the redraw and must be redrawn.
- **Vendor interface audit (2026-12-01, the user: "check all the mechanics").** ENCOS STEPs + installation drawings
  downloaded (approved) to cad/vendor/encos_*; every drive's mounting faces and holes read off the vendor STEPs
  (scratchpad iface/holes.py, faces2.py) and set against the parts. The ENCOS bodies are now the vendor STEPs' outer
  profiles revolved (cad/tools/vendor_profile.py -> cad/src/real/encos_profiles.json; encos.SPEC ring / back / pins).
  Found and fixed:
  - A13720 (shoulder flexion, rotation): its front ring is 20 mm BEHIND the output face (the datasheet drawing had 3;
    a nose r 62 / 47 / 35 in front of it). The chest side frame now carries a 20 mm ring (r 72..84, windowed between
    the bolts) down to it, 12 x M4 x 40 through both. Its output has 3 x M5 on 40 + 3 x M5 on 50 + 3 x 6 dowels on
    54.4 (3 x M5 alone hold ~60 N.m by friction against 400 peak): shoulder bracket and humerus now use all of them.
  - Lidar guard tube: its run over the top plate stayed at z 516 when the plate went up 23 mm for the A13720s -- it
    went through both flexion drives' tops (pre-existing, hidden by the old envelope's fin grooves). Now at z 539 (ZG)
    on the plate, saddles with it.
  - A8112 (waist, hip yaw): the rear bolt face is 51 behind the output (not 42) and the r 52.5 body runs to it (rear
    cover r 44.4 x 2). Yaw sockets: the deck flange's bore r 53.5 (was 46), its 6 x M4 on r 57.75 (were 52.5, inside the
    drive); torque pins, reliefs and the deck / pedestal recesses moved to the real faces. Front ring at -3.5 (had -3).
  - A10020-P2-24: front ring at -3.5 (had -3); its output 3 x 6 dowels on 35 added to the cartridge hub. (Its cable
    hole is 8 mm: no harness runs through an A10020.)
  - AK80-64 (forearm roll): its mounting holes are AXIAL (8 x M3 on 89, 8 deep, in the front shoulder 8 behind the
    output face), not the radial M3 drawn: the forearm has an inner flange under that shoulder (r 41..49.5); the output
    is 6 x M4 on 28 (was drawn on 32) + 2 x 3 dowels.
  - AK60-39 (finger): mounting 8 x M3 on 68 (on 71 sit the housing's own counterbored screws); output 3 x M4 on 30 +
    3 x 4 dowels on 28.5 (the hook had 6 x M4 on 30, three on nothing).
  - X15 (abduction, elbow) and AKE90-8 (wrist, ankle): the drawn interfaces match the vendor files.
  Zero-pose fit after the fixes: every drive touches its mounts, no overlap (two 5-6 mm3 face-coincidence slivers).
  FEA after the fixes: chest 49, pelvis 189, forearm 114, hand 81, hook 84, shoulder bracket 231, humerus 249 MPa.
- **Vendor bearing ratings vs one-hook equilibrium hang** (scratchpad bearing_env2.py, 20000 envelope samples):
  flexion A13720 9008 239 N.m (rated 300), rotation A13720 287 (300; p99 241), abduction X15 336 N.m, elbow X15 283
  N.m (MyActuator publishes 5.4 kN axial / 6 kN radial, no moment rating), finger AK60-39 1.0 kN axial + 49 N.m
  (CubeMars publishes nothing). Added bearings: KD045XP0 230 N.m, RB5013 172 / 129 N.m. Static only; dynamic peaks
  higher. To ask: MyActuator (X15 moment rating), CubeMars (AK60-39 / AKE90-8 / AK80-64 output bearing ratings).
- Harness redrawn on the 0.85 robot (cad/src/real/harness.py) for the look only (no clearance or slack checks, the
  user's call); robot_stand / robot_hang.step carry it again.
- **Machinability pass (2026-12-01/02, cad/tools/dfm_scan.py over the 53 quote STEPs).** cad/src/real/cnc.py
  `@machined` rounds every inside corner no end mill reaches as a floor/wall edge to R3 (else 1.5 / 1) on 20 part
  functions: 745 such edges -> 142, the rest turned grooves/bore steps or acute junctions the tool radius settles
  (drawing note: unspecified inside radii = tool radius, R3 max). Thin walls fixed at the source: spiral-ring lands
  (wrist link cup 0.1 -> 1.5, yaw cup 0.6 -> 1.6, cartridge flange 0.4 -> 1.5 with a lip), the rotation drive's
  rear boss window (0.2 mm wafer), the waist pedestal's rear boss removed (1 mm wafers), M5 head pockets that
  met bores (shoulder bracket, forearm; the forearm's hub-to-arm crevice filled), humerus counterbores off the
  dowels, deck r 63 round the yaw M4, yaw link sleeve windows through, guard tube 2 mm up (clamps had 0 mm under
  it), head pedestal shelled 4 mm (core walls were 0.03), lidar blocks re-outlined (0.5 mm walls, knife ends),
  foot M10 through and heel R6 -> C1, encoder cable grooves dropped (clipped on), readhead pockets +1 mm a side.
  Interface error found: the A13720's rear face has 20 x M4 UNEVEN (encos.rear_angles); the upper arm's cap had
  them at 18 deg. FEA all <= 249 MPa (x1.4), check_full real passes, arms >= 1.42x, 108.76 kg.
  Signed off 2026-12-02 (docs/design_review/fix*.png): (1) the 8 x M4 under the RB5013 cups (wrist link, gimbal)
  are small-head (head <= 6, counterbore 6.3: a 7.5 one reached r 40.5 past the cup's r 40 bore); (2) the A10020
  cartridge hub is its own turned part (cartridge_hub, x6): shoulder UNDER the RB7013 inner ring, the plate's
  boss (hub_seat) clamps it from above, 6 x M5x35 from the plate's outer face + 3 x 6 dowels (the ring had no
  drive-side retention and the M5 heads were shut in under the plate); roll yoke: those bolts before the pitch
  drive goes on; (3) ankle cranks: 6 x 10 mm access holes in the outer arm (it covered the M5), its hub r 28;
  the cranks go on before the 6004 supports. Also fixed: crank L's M5 holes were 2 mm sealed stubs (code), calf
  inner's jog hollow was a sealed void (now open to the back).
- Open: a roll-drive output encoder; rl/mjx_fit's arm stand-ins (urdf/real/mjx_arm_fit.npz) are fitted to the old arm.
- Build completion pass (2026-12-02, user: "finish the mechanics; electrics on the robot only"):
  - Done: foot rod ends Aurora / Timken MW-M10 (right hand, 28 deg on a shoulder bolt, 20.6 kN static), crank ends
    SKF SIL 10 E (left hand): the rod is the turnbuckle; calf.FOOT_RE carries MW-M10's head, ball and shank. The
    ankle sweep found the upper crank's arm tip (r 60) 1 mm into the calf's jog block at crank -52..-56 deg (ankle
    pitch -50..-10): the block is cleared to r 62 round the crank; sweep clear again. Ethernet switch: two BotBlox
    GigaBlox (5-port gigabit boards, 5.1-60 V) side by side over the Jetson. Electrical part numbers chosen (BOM).
  - Found, waiting for sign-off (docs/design_review/fix4-6): the AksIM-2 kits were drawn as 9 x 15 x 6 readheads on
    rings of no catalogue size; the real readheads are arcs (MB080: 97 deg, R 32.2-45, 5.2 thick; the rings come in
    fixed sizes). And the forearm roll AK80-64 has only a motor-side encoder (64:1): its output is unknown at power-on.
    Proposed: MB080 + MRA080BC055 inside the RB5013 cups (wrist flexion: cup, bearing and drive 4.6 mm outboard;
    deviation: 5 mm forward; joint axes unchanged), Big Ring 115 under the forearm sleeve (no length change; the
    readhead's thickness to confirm with RLS), MB022 + MRA022HP008 on the ankle cross's pitch and roll pins (open
    HK cups + thrust washers; the MCU maps pitch / roll to the two crank angles).
  - Signed off 2026-12-02 and drawn (cad/src/real/encoders.py KIT / WFL / WDEV / ROLL / ANK_U / ANK_R): ring 2 + ride
    0.2 + readhead 5.2 + 0.4 + a 1.4 mm wall + the spiral ring's groove = 10.6 mm from the turning plate's face to its
    RB5013 (A.ENC_GAP; the drawing's 4.6 / 5 left out the groove and its wall). Flexion: cup, RB5013, flange and drive
    7.2 mm outboard (FX_Y 305.35). Deviation: the hand's back plate 7.6 mm back (x 14.4 .. 24.4) instead of the drive
    forward (its front-top corner, flexed 25 up, has 2 mm to the wrist link's disc); drive, cup, finger, hook stay. The
    hubs through the rings r 27.4 (55 H7 bore), the inner rings' land r 25 .. 27.4. Readhead housings (lip + wall,
    97 / 65 deg + 16 sectors) on the wrist link (flexion, roll) and the gimbal (deviation). Roll: Big Ring 115 under the
    forearm sleeve, readhead in the wrist link's top plate (no length change).
  - Ankle, changed after the sweep (caps on the cross's +y pitch pin and front roll pin met the upper rod and the
    lower drive at pitch -50 / -40): MB022 on the UPPER CRANK's stub end (spigot 8 h6, cap on the upper support plate,
    |y| 81.5 .. 97.5, outboard) and on the cross's REAR roll pin (HK1212 open cup, DIN 471-12 + 0.5 mm washer, cap on
    the yoke's rear cheek, which got an r 22.5 pad). The MCU solves the ankle pitch from (crank U, roll) with
    calf.ankle_cranks and gets crank L. The 2026-12-03 closure check supersedes the previous sector estimate at pitch
    31 .. 40: these poses at roll +14 cannot close. Over the revised limits the sampled upper-crank pitch slope at
    fixed roll remains positive (minimum 0.189 deg/deg on a 0.25 deg grid). Crank ring pockets and calf readhead pockets removed.
  - Checks after: every changed part one valid solid; arm sweeps (roll +-85, flexion +-25, deviation -30 .. 20,
    finger -90 .. 20, elbow -100 .. 0) clear; ankle (pitch -50 .. 40 x roll +-14) and knee (0 .. 125) sweeps clear;
    FEA wrist link 97, gimbal 138, hand 65, forearm 110, calf 166, foot 105 MPa; scan: gimbal 0.73, wrist link 1.0 mm
    min walls, hand 0.3 (as before: the torque-pin slot beside the circlip groove, the sleeve's edge).
  - Also open: the finger latch solenoid is drawn 11 x 6 x 12 mm, smaller than any 2-5 mm stroke solenoid on sale
    (Adafruit 412: 34.4 x 14 x 17, 5.5 mm, 0.5 N start); the small-head M4 has no verified part number (DIN 912 /
    7984 M4 heads are 7 mm: a 7.5 counterbore can be cut under the cup's r 40 bore with a T-slot cutter); the X15's
    tilting-moment rating is unpublished (5.4 kN axial, 6 kN radial only).
  - 2026-12-03 (BOM only, CAD unchanged): every sensor node now has a 48 -> 5 V buck (TI LMR36015ARNXR, 1.5 A)
    + 5 -> 3.3 V LDO (TLV75533): AksIM-2 needs 4.5-5.5 V (max 150 mA each, 3 on a wrist node) and the TCAN1462's
    VCC is 4.5-5.5 V; the old 3.3 V-only LMR36006 could power neither. Latch solenoid chosen: Ledex STA 195203-237
    (push, 60 deg plunger, 24 V continuous, 142 ohm; body dia 13.2 x 26.7 + 6.35 bushing 3/8-32, rod dia 1.6 out 19;
    25 g; at 2.5 mm ~1.7 N at 25 % duty, ~0.8 N continuous, 3.2 N holding; no return spring). Driven from 48 V
    (16 W pull-in <= 0.5 s, then 50 % PWM hold); the finger closes a few degrees to unload the teeth before it pulls.
    Still to do: redraw it in the hand (needs sign-off), pawl torsion spring part number.
  - Fix 7 (signed off 2026-12-03, docs/design_review/fix7_finger_latch_solenoid.png, in arm.SOL / hand() /
    finger_latch()): the solenoid along x behind the pawl, its mid plane, 9 mm over the pivot; its bushing threads
    into a 6.5 mm wall on the hand (3/8-32 UNEF, set the 2.5 mm gap, Loctite 222); the roof runs from the wall to a
    spring seat on the other side. Return spring Lee Spring LC 014BB 05S (dia 4.78 x 12.7, 0.233 N/mm) coaxial with
    the rod, installed 11.2 in a dia 5.2 x 3 pocket: 0.35 N engaged, ~1.0 N released. Seated, the pawl has turned 23
    deg (tip r 36.8 vs teeth r 34); lifted pawl clear of the ratchet over finger -50 .. 5. Hand 630 g (+19), one solid;
    arm sweeps clear; DFM no new thin spots. Found while checking (pre-existing, not changed): at finger +20 the
    ratchet sector's end grazes the hand's back plate (14 mm3, x 14.4 .. 16.8), clear up to +15.
  - Fix 8 (signed off 2026-12-03, docs/design_review/fix8_ratchet_backplate.png): the back plate is cleared to r 35
    round the finger axis from y 214.5 out through the plate's edge (148 mm3, -0.4 g; the encoder ring face x 24.4
    and its M2.5 holes untouched). Ratchet >= 1.0 mm off the hand over finger -90 .. 20; arm.py's __main__ now
    sweeps the finger (hook + ratchet vs hand, finger drive, latch; the pawl excluded, it rides the teeth).
  - Fix 9 (2026-12-03, docs/design_review/fix9_hand_knife_edges.png; the user: "sửa dứt điểm hết"): the hand's finger
    sleeve ends made radial round the finger axis (arm._fwedge): 90 .. 122.9 deg (y 156 .. 195) and 25 .. 48 deg
    (y 169.5 .. 195, the deviation cup's slot). Three 37-62 deg knife edges gone; hand -7.2 g.
  - Retaining-ring grooves checked against catalogues (2026-12-03, same instruction):
    - RB5013 hubs (gimbal flexion, hand deviation): were 1.2 wide to dia 47.6 labelled DIN 471, no ring in the BOM.
      DIN 471-50 (groove 47.0 x 2.15) cannot go there: its floor (r 23.5) meets the torque pins' slots (pins on r 20,
      shank 6, set by the AKE90 output), and a notch to open one into the other is filled back by the R3 relief.
      -> Smalley VSM-50 (light spiral, ring 0.79; groove dia 48.52 x 0.99, groove yield 18.0 kN) from the inner
      ring's face (arm.CLIP); pin slots r 16.4 .. 23.2 (0.8 mm float, was 16.5 .. 23.5): 1.06 mm between them.
    - Wrist link: the flexion readhead's cable channel (dia 3.2) ran inside the hood's 3 mm wall (0.1-0.2 mm skins):
      now centred on the readhead room's roof (r 45.5) under an r 4 boss.
    - Hand: the deviation encoder ring's 8 x M2.5 clocked half a pitch (encoders.ring_holes phase): one sat 0.55 mm
      off the ring plate's step.
    - RB5013 cups: Smalley VHM-80 (groove dia 82.34 x 1.12); the drawn 82.4 x 1.2 is within it, unchanged.
    - RB7013 cartridge flanges: Smalley VHM-100 (groove dia 102.34 x 1.12); was dia 102.0 (too shallow) -> 102.34.
    - KD045XP0 cups (wrist link's forearm bearing, hip yaw link): Smalley VH-550 (5.500 in; groove dia 143.21 x
      1.70); were 142.5 x 1.2, which no catalogue ring fits -> 143.21 x 1.70, cups 0.5 mm taller (1.5 / 1.6 over it).
    - BOM: VHM-80 x4, VSM-50 x4 (new), VH-550 x4, VHM-100 x6 (new).
  - Thin-spot pass over all 55 quote parts (2026-12-03). The scan's "thin" ray hits read small near any convex edge
    under 90 deg, so each hit < 1 mm was classed by the nearest edge and its angle: 60-90 deg edges within 0.3 mm
    (lidar blocks, side frames, nuts, guard clamps, waist pedestal windows, yaw link, calf plate, yaw socket, deck
    rib) are ordinary edges (break all sharp edges 0.2-0.5 per ISO 13715 on the drawings); 45-60 deg (shoulder
    bracket) accepted with the same note. Fixed, being knife edges or real thin walls:
    - finger ratchet: 0.4 mm land on every crest (were 42 deg knife edges); pawl still clear lifted, seated engaged;
    - head pedestal: the disc runs 2 mm further back over the neck (the neck's loft met it almost tangent: a 3 deg
      feather). Found on the way: the 12-01 "4 mm shell" never existed (offset() returned a solid neck), so no cable
      channel; now two bores meeting inside the neck, 14 up from under the flange and 18 along the lidar's axis
      through the disc (a 7 mm blind pocket under the flange had left 0.5 mm to the neck's wall); 427 g (was 383);
    - foot: the rod-end grooves are flat-bottomed slots open to the back (the heel's sides cut the round grooves'
      lower halves at 41 deg, and the slanted side met a slot wall at ~30 deg); foot -16 g;
    - deck: the waist pedestal's M5 at +-35 deg (were +-25: counterbores 0.7 mm off the front face);
    - encoder cap: the MB022 lip bore r 11.5 -> 11.2 (the readhead's tapped M2 had 0.7 mm to it, now 1.0).

## 2. Mass budget (converged)

| | kg |
|---|---|
| actuators (31 on joints, 2 per ankle) | 57.9 |
| brackets / links (0.25 kg per kg of limb actuator) | 14.5 |
| fixed: torso structure, battery (1.6), Jetson, IMU, CAN, 4 lidars + cage, head riser, feet, harness | 14.8 |
| waist actuator | 0.75 |
| **total** | **87.9** |

## 3. Kinematics

**Legs** (KAIST/H1-style): hip **yaw -> roll -> pitch**, the three axes crossing at the hip
centre; hip centres **200 mm** apart (was 170, see 3.1); thigh 0.34 m, calf 0.34 m, ankle axis 0.06 m over the
sole; foot 0.22 m (toe 0.15 ahead, heel 0.07 behind the ankle). The knee actuator sits high
on the thigh (near the hip axis) driving the knee through a four-bar; both ankle actuators
sit high on the calf driving the foot through two rods (pitch together, roll against).

| Joint (left; right mirrored) | Range deg |
|---|---|
| hip yaw (+ = toe out) | -45 .. 35; both feet toe-out at once: at most 15 each (software). 2026-11-30: the leg hangs on a thin four-point bearing (KD045XP0 class) round the yaw drive, which floats on torque pins (its own output bearing is rated 98 N.m); the roll drive moved 12 mm back (XW -162) to make room; limits re-swept unchanged (one leg 40 out with the other at 0, both 15) |
| hip roll (+ out) | -20 .. 45 |
| hip pitch (- = thigh forward) | -110 .. 30 (was -125; 2026-11-30 the hip-yaw bearing's cup meets the thigh past -110 at roll 0, -105 at roll 15, -100 at roll 30); past -100 the hip roll stays <= 15 (the knee actuator swings in under the pelvis: cad/src/real/pelvis.py) |
| knee | 0 .. 125 (was 0 .. 135; the re-searched four-bar, 2026-11-30) |
| ankle pitch (+ = toe down) | **-50 .. 22** throughout roll ±14 (2026-12-03). The previous +40 command exceeded rod reach even at roll zero. The CAD closure sweep at 0.25° spacing leaves at least 29.66° between either crank and its rod, measured from collinearity. |
| ankle roll | **-14 .. 14** (user ruling 2026-11-30: the foot's DIN 71802 CS ball joints tilt roll - 0.6 deg against their 15; Unitree G1 uses +-15). Was -30 .. 30 for ankle pitch -10..40, -20 .. 25 toe up (the rods meet the calf: cad/src/real/calf.py) |

**Waist**: yaw, +-45; the AK60-39 sits on the pelvis deck between the hip-yaw actuators, its output 227 mm over the hip centres (210 mm under the shoulders).

**Arms**: v2's order and ranges (shoulder flexion -> abduction -> rotation -> elbow ->
forearm roll -> wrist flexion/deviation as a gimbal (axes crossing) -> finger + hook), on
the full robot's 111 mm head riser. The joint offsets are re-spaced for the larger bodies by
v2's own rules (radius + air + web) when the arm modules are drawn; the arm needs above
already hold at the converged mass.

**Shoulder width (user ruling 2026-11-26, cad/src/real/arm.py).** The abduction axis sits at
y = +-225 mm (136 mm out from the flexion output face), not the 195 the barrel alone needs:
with the rotation A13720 (170 mm across) hanging beside the chest, at 195 the arm turned only
2-8 deg inward before it met the chest, the lidar guard or the pack, and v2's range (-12) is
used by a third of the reference climbs' states (`rl.rsi`, every flexion angle). At 225 it turns
12 deg inward at every flexion angle; the shoulder bracket's hub is a cup (floor on the
flexion output, wall out to y 139). The guard's front hoops moved in to y +-88 (lidar targets
unchanged: footholds -2 points, nothing else). Width over the abduction actuators: 620 mm.

**Hanging arm vs hips (user ruling 2026-11-26: software limit).** With the arm down (shoulder
flexion -40..+60) the elbow sits level with the hips and meets the hip-yaw link's outboard web
(z up to 200, 192 mm off the centre line), the hip-roll crank and rod or the pelvis. The
smallest clear abduction (deg, + = out; cad/src/real/arm.py, legs at zero, 3 deg steps):

| waist | flexion | rotation -70 | -35 | 0 | +45 | +90 |
|---|---|---|---|---|---|---|
| 0 | -30 | -12 | -12 | -12 | -12 | 0 |
| 0 | -10 | -9 | -12 | -6 | 0 | 12 |
| 0 | +10 | 9 | 0 | -3 | 9 | 12 |
| 0 | +30 | 12 | 6 | -3 | 0 | 12 |
| 0 | +50 | 6 | 0 | -3 | -12 | -9 |
| +45 toward the arm | -30 | -12 | -12 | 0 | 3 | 21 |
| +45 toward the arm | -10 | 12 | 6 | 9 | 15 | 21 |
| +45 toward the arm | +10 | 21 | 15 | 9 | 0 | 15 |
| +45 toward the arm | +30 | 9 | 0 | -9 | -12 | -12 |
| -45 | -10..+30 | -3 | -6 | -12 | -6 | 0 |

Raised arms (flexion <= -50) keep the full -12. The controller holds the abduction at or over
this table (interpolated, +3 deg margin); the hips stay as drawn.

### 3.2 Elbow drive (2026-11-26, when the arm was drawn)

The locked 1.5:1 belt carries ~13 kN at 495 N.m on a 75 mm pulley (more than 8M carbon
belts take, as at the hip roll). A crank-rod-lever cannot replace it: over the elbow's 107 deg
the best of 259k searched (A10020 behind the elbow) falls to 1.18 mid-range with 15-16 kN in
the rod. A 1.25 belt on the A13720 (500 N.m) fails the same way: 6.7 kN even on a 150 mm pulley.
No 48 V joint module near 500 N.m was found (2026-11-26). The elbow is a direct MyActuator
RMD-X15-P20-450 (user ruling 2026-11-26; was a direct EC-A13720, 400 N.m, 1.08x at 101 kg):
450 N.m peak / 145 rated, 3.5 kg, 166 x 69 mm (+ the 124 connector boss to 90), from its 2D drawing
(output 12 x M5 on 100, housing front 16 x M5 on 154, rear face 12 x M5 on 157). Rated 72 V; at 48 V
its no-load speed is ~8.3 rad/s (29.9 V/krpm, ratio 20.25; 7.3 on an empty 42 V pack) against the 5.2
the climbs need. Its driver takes 20-80 V (user, from MyActuator, 2026-11-27), so it runs on the one
48 V bus with everything else. Coaxial, hung
by its rear face from the humerus L (12 mm plate with a bore for the boss, an outer lip along the top,
the front reaching x 75 outboard of the forearm: 1.08 kg, FEA 224 MPa at 450 N.m), its axis 97 mm
under the rotation output; the forearm's hub is a ring on its output (6 of the 12 x M5).

### 3.1 Hip packaging change (user ruling 2026-11-25, after the B layout sweep)

Hip pitch and knee actuators sit inside the thigh volume (option B). The hip roll actuator
(A10020 + belt) can only sit behind the hip (the roll axis runs through the hip-pitch
actuator, the thigh sweeps the front), so it swings toward the other leg when the hip yaws.
`cad/tools/real_legs_b.py` (every body pair, 3 mm clearance) at 170 mm hip centres: one leg
toe-out 27 deg, both 10 deg; at **200 mm**: one leg 38 deg out / 45 in, both 15 deg. The user
chose 200 mm. The roll lever grows by 14 mm (0.143 -> 0.157 m in the stance model): need 3.50 ->
3.85 N.m/kg = 338 N.m at 87.9 kg; belt 1.25 (412 N.m, 1.22x) -> **1.4** (462 N.m, 1.37x; rated
140 vs 135 continuous; 9.2 rad/s vs 6 needed). A belt at that torque carries ~9 kN on a 100 mm pulley,
more than the 8M carbon belt data found supports, so the stage is a crank (40 mm, on the
actuator) - rod - lever (56 mm, on the roll shaft) behind the hip, like the knee and ankle;
its ratio rises toward the range ends (~1.4 mid, ~1.7 at the ends). The elbow's 1.5 belt
(495 N.m) failed the same check: see 3.2. Width: 318 mm over the thighs. The hip-yaw
output face sits 110 mm over the hip centre (the pitch actuator's roll sweep), the pelvis
bridges in front of the roll actuators and is cut open behind them.

## 4. Evidence per task

| Task | Status | How |
|---|---|---|
| hang / climb by hand (static hold, any arm pose) | verified (1.3x) on the 63.85 kg CAD robot; scaled to 87.9 kg | `check_full.py arms_static`, then the sizing |
| arm speeds over the 27 reference climbs | verified (>= 2.8x) | `check_full.py arms_dynamic` |
| sit-to-stand 42 cm | verified, knee 12 %, hip 16 % of the envelope | `run_check.py sit_stand` (inverse dynamics, centre of pressure on the sole) |
| stairs 18 cm up / down | verified, knee 173 N.m (43 %) | `run_check.py stairs_up/down` |
| step onto a 40 cm box | verified, knee 183 N.m (46 %), knee 112 deg | `run_check.py box` |
| squat jump | verified **~0.25 m** clean (42 V); 20-27 cm at 55-67 V | `gait_sim.py jump` (contact sim, torques clamped to the envelopes, CEM) |
| running 3.5 m/s | **estimated, not proven**: per kg like KAIST (knee 400 N.m @ ~12 rad/s vs 320 @ 10; ankle 2x170 @ 22 vs 2x176 @ 20) but 88 vs 75 kg; a hand-tuned controller falls even with 5x actuators (controller-limited) | proof needs an RL policy or CasADi collocation (deferred by the user) |

## 5. Open items (to settle before / during CAD)

- **Battery (2026-11-29)**: 12S4P (36.0-50.4 V, 20 Ah, ~3.8 kg), because 13S's 54.6 V full charge is over the CubeMars drivers' 52 V; brake chopper at 51 V, two STM32H723 motor controllers, Ethernet switch: docs/superpowers/specs/2026-11-29-electrical-architecture.md. Before: **(user ruling 2026-11-26)** a backpack, 13S4P 21700 high-drain 5 Ah cells, 20 Ah / ~0.96 kWh, ~4.1 kg with case and BMS, on rails on the chest's back plate (cad/src/real/torso.py). Was 13S6P 30 Ah / 6.1 kg (2026-11-25), before that 288 Wh (13S 6 Ah)
- **Lidars (user ruling 2026-11-25)**: three RoboSense Airy (360 x 90 hemisphere): chest front +20 deg up and -30 deg down (proud of the front face), one on a mast at the back of the top plate +20 deg up toward the back; chosen by cad/tools/lidar_airy_study.py over every 1-4 combination; no guard cage
- **Mass and strength (2026-11-26)**: every structural part checked at peak loads with a voxel FEA
  (cad/tools/real_fea.py, real_stress.py: 3 x weight on one leg + every actuator at peak, element stress x 1.4
  <= 200 MPa = 7075 yield / 2.5). The first drawings failed (261-403 MPa: loads went through single flat
  plates off-centre); the fixed parts pass (thigh 180, hip-yaw link 176, roll yoke 158, pelvis 118, calf 118,
  foot 110, chest 52 MPa) but weigh more: one leg's structure 9.5 kg = 0.78 x its actuators (budget 0.25).
  Projected robot ~108 kg against 87.9: margins fall to ankle 1.02x, shoulder flexion 1.06x, knee 1.10x, hip
  roll 1.12x. Not acceptable as is; options: a lighter structure method (carbon tubes for thigh / calf,
  shells, FEA-guided pocketing, a standard criterion: rare peaks <= 0.6 x yield, running loads vs fatigue),
  or re-sizing the actuators at the real structure ratio.
  User ruling 2026-11-26: lighter structure. Criterion moved to the usual one (rare peaks, surface stress
  <= 260 MPa = 0.52 x yield; the running stride's ~0.6 x then under 7075's ~160 MPa fatigue strength).
  Shelled / ribbed / pocketed to it: thigh 1.98 kg (239 MPa), hip-yaw link 1.60 (235), roll yoke 1.08 (164),
  calf 1.60 (130), foot 1.18 (110), pelvis 1.63 (226), chest 3.25 (52). One leg 8.6 kg = 0.71 x its
  actuators; robot ~106 kg; margins ankle 1.04x, shoulders 1.09x, wrist 1.11x, knee 1.12x, hip roll 1.14x.
  Machined 7075 plate construction does not reach the 0.25 x the sizing assumed.
  Arms drawn (2026-11-26, cad/src/real/arm.py, every part one solid, FEA <= 260 MPa): shoulder bracket
  0.84 kg (165 MPa), upper arm 1.23 (167), humerus 1.18 (245; an L on the elbow's rear ring, the user's
  call -- the U on both rings was 1.05 kg, 203 MPa), forearm 0.89 (221), wrist link 0.48 (174), gimbal
  0.33 (181), hand 0.38 (187), hook 0.35 (45): 5.67 kg per arm = 0.34 x its actuators (with the flexion
  one). Wrist (user's call): the deviation AKE90 centred on the wrist centre under the forearm, output
  forward at x 27; the flexion one outboard (output y 302); the finger 97 mm under W (v2 93.5).
  Robot as drawn 101.5 kg (legs 17.2 + 25.5 actuators, arms 11.3 + 28.7 + 4.4 shoulder
  flexion, chest/head/guard 3.8, pack and electronics 7.8, pelvis/waist 2.8); with harness, fasteners,
  bearings and pins (not drawn, ~3-4 kg) ~105 kg against 87.9. Margins at 105 kg: elbow (direct A13720)
  and ankle 1.05x, shoulder flexion 1.09x, abduction 1.10x, wrist 1.11-1.12x, knee 1.13x, hip roll 1.15x,
  rotation / hip yaw 1.22x, finger 1.23x, hip pitch 1.29x, forearm roll 1.41x.
  13S 15-20 Ah pack (~720-960 Wh, ~4-5 kg) is the realistic choice; it adds 2.5-3.5 kg the
  budget above does not carry.
  Mass round (user ruling 2026-11-26: no material change -- 7075 is already the lightest common
  metal for these strength-limited parts; AZ31B / ZK60 magnesium, carbon plate and titanium were
  compared): FEA-guided trims, each drawn and FEA'd again: chest 2.92 -> 2.29 kg (63 MPa), pelvis
  1.63 -> 1.50 (240), calf 1.57 -> 1.28 (knee hub 80 -> 60 mm, 142 with the 4.6 kN ankle rods), foot
  1.18 -> 1.08 (toe / heel / edge 121 / 35 / 88), upper arm 1.23 -> 1.15 (183), shoulder bracket 0.84
  -> 0.79 (168), hook 0.35 -> 0.27 (palm and lip 8 mm, the throat unchanged; one-hand 3 g catch
  232 MPa). Thigh, hip-yaw link, roll yoke, forearm, wrist link, gimbal, hand and the linkage parts
  kept: their idle material is bolted clamp round the actuator outputs or they carry 40-115 MPa
  through (the thigh also deflects 10.4 mm at the knee at peak load). With the 20 Ah pack and the
  X15 elbow: robot drawn 98.3 kg, ~101.8 kg with harness, fasteners and bearings.
  Arm shortened (user ruling 2026-11-27, "keep this length"): shoulder to hook tip 770 -> 729 mm by
  closing the gaps between the drives (rotation output 200 -> 186 mm under the shoulder axis, forearm
  roll 156 -> 154 under the elbow, wrist centre 110 -> 85 under the roll output); upper arm 283 mm,
  forearm 239, hand 207 (+18 % on a 1.40 m person, was +25 %). The upper arm's back plate got r 20
  top corners to clear the bracket at abduction -12: 1.08 kg, 177 MPa. The humerus is really 1.08 kg
  (an OCC union on coincident faces had dropped 18 cm3; faces now inset 0.5 mm). Forearm 0.98, wrist
  link 0.43. Every joint range clears; arms raised overhead and crossed inward still touch the lidar
  guard and chest (as before the change), left to the controller's self-collision limits. urdf/real
  regenerated from it (102.59 kg): climbing-envelope margins measured on that model (check_full.py
  real_arms) elbow 1.28x (was 1.21 on the 770 mm arm), shoulder flexion 1.21 (1.19), abduction 1.31
  (1.27), rotation 1.41, forearm roll 1.74, wrist 1.17-1.19 (unchanged: hand and hook), finger 1.44.
- **ENCOS**: hollow-shaft bore (only the P2-24's 7 mm is published), maximum bus voltage,
  mounting drawings (the datasheet's dimension pages are images) -- ask ENCOS.
- **AKE90-8**: torque-speed curve (assumed flat to 60 % of no-load), driver choice.
- **Cooling**: rated torques are continuous at the vendors' heat-sink conditions; the shells
  must leave the housings' faces open to air or carry fins.

### Revalidation, 2026-12-03

Current drawing inputs, superseding earlier component revisions above: see [mechanical revalidation](../../design_review/2026-12-03-xac-minh-va-sua.md). Ankle pitch −50 to +22 degrees, roll ±14 degrees; simultaneous pitch/roll output torque caps ±75/±40 N·m. The two MRA022 bores use a Ø8 r6 locating shaft per MBD01_15. See the current BOM for all three encoder interfaces and part numbers. Manufacturing release is on hold.

The reinforced CAD weighs 112.9001 kg. The six reinforced structures meet the 260 MPa review threshold in the 118 kg sizing cases. Whole-robot release remains on hold for the hook catch and shoulder operating envelope. See the [reinforcement and mesh convergence report](../../design_review/2026-12-03-gia-cuong-6-chi-tiet.md).
