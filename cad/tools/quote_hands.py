"""Issue per-robot quote codes from current left master STEPs, and check each import.
Run after regenerating the master files. All right-side coordinates are in the
same kind of frame as the master (torso, leg, calf, or cap). See the review.
"""
import csv
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import build123d as bd
import numpy as np
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps

ROOT = Path(__file__).resolve().parents[2]
Q = ROOT / "cad/STEP/real/quote"
REGISTER = ROOT / "docs/design_review/quote-parts.csv"
# Key = STT in the mechanical BOM, independent of spreadsheet row placement.
NAMES = """head_pedestal shoulder_bracket upper_arm humerus thigh yaw_link side_frame_L side_frame_R
bottom_plate top_plate front_plate back_plate waist_ring waist_clamp_ring lidar_block_front-up
lidar_block_front-down guard_clamp_1 guard_clamp_2 guard_clamp_3 deck waist_pedestal yaw_socket_L
yaw_socket_R waist_bearing_nut yaw_bearing_nut_L yaw_bearing_nut_R hook hand gimbal forearm
wrist_link forearm_bearing_nut finger_ratchet finger_pawl roll_yoke cartridge_hub calf_inner
calf_outboard_plate calf_rear_tie_1 calf_rear_tie_2 calf_rear_tie_3 ankle_crank_U ankle_crank_L
ankle_support_U ankle_support_L cross foot encoder_cap""".split()
PAIR = {52,53,54,55,56,67,68,69,77,78,79,80,81,85,87,88,92,93,94,95,97,98,83,128}
# Reflection symmetry plane of the master (axis, offset), with qty/robot.
# The product of this reflection and y -> -y is a proper rigid placement.
COMMON = {82:("x",0,2),84:("y",228,2),86:("z",0,6),
          89:("y",0,2),90:("y",0,2),91:("y",0,2),96:("y",0,2),127:("x",-30,2),332:("x",0,2)}
# (2026-12-05) the rear power shelf's parts (M303-306, M309-313) are gone; the kept codes keep their numbers
BAY_MASTERS = {300: "anchor_crossbeam", 301: "anchor_retainer_L", 302: "anchor_retainer_R",
               307: "power_pack_cradle", 308: "power_pack_keeper"}
AXES = {"x":(1,0,0), "y":(0,1,0), "z":(0,0,1)}


def read_one(path):
    shape = bd.import_step(path)
    if len(shape.solids()) != 1 or not shape.is_valid:
        raise ValueError(f"Invalid master or export: {path}")
    return shape


def entry(num, code, file, qty, side, basis):
    return (num, code, str(file.relative_to(Q)), qty, side, basis, sha256(file.read_bytes()).hexdigest())


def properties(shape):
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape.wrapped, props, 1e-9, True)
    return props


def mesh_volume(shape):
    points, triangles = shape.tessellate(.005, .05)
    p = np.array([tuple(v) for v in points])
    a, b, c = (p[np.array(triangles)[:, i]] for i in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()/6)


def check_export(expected, path):
    got, expected = read_one(path).solids()[0], expected.solids()[0]     # a compound of one will not subtract
    a, b = properties(got), properties(expected)
    if (len(got.faces()) != len(expected.faces()) or
        abs(a.Mass()-b.Mass()) > max(.04, b.Mass()*1e-5) or
        a.CentreOfMass().Distance(b.CentreOfMass()) > .001):
        # STEP periodic surface reparameterisation can change the numerical
        # mass integral. Test both material differences on the trimmed solids.
        # (2026-12-23) the wrist link's boolean fails too (its exact mass is 28 mm3 off, its fine mesh's 0.01).
        if abs(mesh_volume(got)-mesh_volume(expected)) <= max(.04, b.Mass()*1e-6):
            return
        for delta in (got-expected, expected-got):
            if delta and any(s.volume > .001 for s in delta.solids()):
                raise ValueError(f"STEP round-trip mismatch: {path.name}")


def main():
    (Q/"right").mkdir(exist_ok=True)
    rows = []
    with TemporaryDirectory(dir=Q) as tmp:
        pending = []
        for num, name in [*enumerate(NAMES,51),(123,"guard_tube"),(127,"finger_pawl_pin"),(128,"encoder_cap_crank"),(332,"finger_clamp_disc")]:
            file = Q/(name+".step")
            if name in {"side_frame_L", "side_frame_R", "back_plate"}:
                revised = Q.parent / "revision" / file.name
                shape = read_one(revised)
                temp = Path(tmp) / file.name
                temp.write_bytes(revised.read_bytes())
                pending.append((temp, file))
                file = temp
            else:
                shape = read_one(file)
            code = f"M{num}"
            if num in PAIR:
                qty = 1
                rows.append(entry(num,code+"-L",file,qty,"L","master"))
                reflected = shape.solids()[0].mirror(bd.Plane.XZ)
                reflected.label = code+"-R"
                output = Q/"right"/(name+"_RH.step")
                temp = Path(tmp)/output.name
                bd.export_step(reflected,temp)
                check_export(reflected,temp)
                pending.append((temp,output))
                record = list(entry(num,code+"-R",temp,qty,"R","local y -> -y"))
                record[2] = str(output.relative_to(Q))
                rows.append(record)
            elif num in COMMON:
                axis, offset, qty = COMMON[num]
                normal = AXES[axis]
                mirror = shape.mirror(bd.Plane(origin=tuple(offset*n for n in normal),z_dir=normal))
                common = shape & mirror
                if not common or abs(shape.volume-common.volume) > .005:
                    raise ValueError(f"{name}: common-part symmetry changed; split the handed codes or requalify")
                rows.append(entry(num,code,file,qty,"L+R",f"symmetry {axis}={offset:g} mm; overlap within 0.005 mm3"))
            else:
                side = "L" if name.endswith("_L") else "R" if name.endswith("_R") else "central"
                record = list(entry(num,code,file,1,side,"existing master"))
                record[2] = file.name
                rows.append(record)
        for num, name in BAY_MASTERS.items():
            master = Q.parent / "revision" / (name + ".step")
            read_one(master)
            temp = Path(tmp) / master.name
            temp.write_bytes(master.read_bytes())
            dest = Q / master.name
            pending.append((temp, dest))
            side = "L" if name.endswith("_L") else "R" if name.endswith("_R") else "central"
            record = list(entry(num, f"M{num}", temp, 1, side, "current bay master"))
            record[2] = dest.name
            rows.append(record)
        for name in sorted([*Q.glob("waist_torque_pins_*.step"),*Q.glob("yaw_torque_pins_*.step")]):
            read_one(name)
            rows.append(entry(119,"REF-"+name.stem,name,0,"reference","purchased shoulder screw; see BOM 119"))
        for temp, dest in pending:
            temp.replace(dest)
    with REGISTER.open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["BOM_STT","part_code","quote_relative_STEP","quantity_per_robot","side","basis","sha256"])
        writer.writerows(rows)
    print(f"{len(rows)} file references verified; {len(PAIR)} right-hand exports.")


if __name__ == "__main__":
    main()
