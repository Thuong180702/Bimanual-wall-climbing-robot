"""Write every machined master of the real robot from the code into cad/STEP/real/quote (those quote_hands.py reads
from revision/ there too), only where the file is not what the code draws. Then run quote_hands.py.

    .venv/bin/python cad/tools/export_real_masters.py [--dry] [arm|chest|legs ...]

(2026-12-23: 14 of the quote files were older than the code; a hand kept list of what to re-export missed them.)"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"cad/src"))
from cadgen import build123d as bd
from quote_hands import BAY_MASTERS, check_export

REAL = ROOT/"cad/STEP/real"
FROM_REVISION = {"side_frame_L", "side_frame_R", "back_plate", *BAY_MASTERS.values()}


def masters(group):
    """{file stem: solid}"""
    if group == "arm":
        from real import arm as A
        latch = A.finger_latch()
        out = {n: getattr(A, n)() for n in ("shoulder_bracket", "upper_arm", "humerus", "forearm",
                                            "wrist_link", "gimbal", "hand", "hook", "finger_ratchet")}
        out.update(forearm_bearing_nut=A.forearm_bearing_parts()["forearm bearing nut"], finger_pawl=latch["finger pawl"], finger_pawl_pin=latch["finger pawl pin"],
                   finger_clamp_disc=A.finger_drive_parts()["finger clamp disc"][1])
        return out
    if group == "chest":
        from real import torso as TO
        return {n.replace(" ", "_"): p for n, p in TO.chest_parts().items() if "dowel" not in n}   # dowels: bought
    # not the cartridge hub and the encoder caps: their files stand in the part's own frame, and nothing drew them again
    from real import calf as K, hip as H, pelvis as P, thigh as T
    out = {n.replace(" ", "_"): p for n, p in {**P.pelvis_parts(), **K.calf_parts()}.items() if "torque pins" not in n}
    out.update(yaw_link=H.yaw_link(), roll_yoke=H.roll_yoke(), thigh=T.thigh(), cross=K.cross(), foot=K.foot())
    for s in "UL":
        out["ankle_crank_"+s], out["ankle_support_"+s] = K.crank(s), K.ankle_support(s)
    return out


def main(groups, dry=False):
    for group in groups:
        for name, shape in masters(group).items():
            assert len(shape.solids()) == 1 and shape.is_valid, name
            shape = shape.solids()[0]                  # some come as a compound of one
            for d in ("quote", *(("revision",) if name in FROM_REVISION else ())):
                path = REAL/d/(name+".step")
                if path.exists():
                    try:
                        check_export(shape, path)
                        continue
                    except ValueError:
                        pass
                print(f"{group}: {d}/{name}.step {'differs' if path.exists() else 'is missing'}", flush=True)
                if not dry:
                    shape.label = name
                    bd.export_step(shape, path)
                    check_export(shape, path)
        print(group, "done", flush=True)


if __name__ == "__main__":
    main([a for a in sys.argv[1:] if a != "--dry"] or ["arm", "chest", "legs"], "--dry" in sys.argv)
