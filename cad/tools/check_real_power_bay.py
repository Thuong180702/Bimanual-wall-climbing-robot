"""Check the compact power layout (2026-12-05): the pack, the E-stop and the power distribution board against
the chest hardware, and the pack's way out (keeper off, lift, back away)."""
from pathlib import Path
import sys

CAD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAD / 'src'))
from real import torso
from cadgen import build123d as bd


def overlap(a, b):
    return getattr(a & b, 'volume', 0.0)


def main():
    fixed = {**torso.chest_parts(), **torso.shoulder_actuators(), **torso.cage(), **torso.lidars(),
             "head pedestal": torso.head_mount()}
    bay = {n: bd.Pos(*c) * bd.Box(*size) for n, (c, size, _) in torso.bay().items()}
    for name in sorted(torso.POWER_LAYOUT) + [torso.PACK_NAME]:
        for other, shape in (fixed | bay).items():
            if other != name and (v := overlap(bay[name], shape)) > 0.1:
                raise ValueError(f'{name} / {other}: {v:.2f} mm3')
    # the pack's way out: keeper bar off, lift PACK_LIFT, then 150 mm back
    c, size, _ = torso.bay()[torso.PACK_NAME]
    lift = torso.PACK_LIFT
    removal = bd.Compound([bd.Pos(c[0], c[1], c[2] + lift / 2) * bd.Box(size[0], size[1], size[2] + lift),
                           bd.Pos(c[0] - 75, c[1], c[2] + lift) * bd.Box(size[0] + 150, size[1], size[2])])
    for name, shape in (fixed | {torso.ESTOP: bay[torso.ESTOP]}).items():
        if name == torso.PACK_KEEPER:
            continue
        if (v := overlap(removal, shape)) > 0.1:
            raise ValueError(f'pack extraction / {name}: {v:.2f} mm3')
    print('pack way out: clear; nearest', min((round(s.distance_to(removal), 1), n) for n, s in fixed.items()
                                               if n != torso.PACK_KEEPER))
    for name, part in fixed.items():
        if name.startswith(("power ", "anchor ")):
            assert part.is_valid and len(part.solids()) == 1, name
    print('power layout: no overlaps;', ', '.join(f'{n} {s}' for n, (_, s, _) in torso.POWER_LAYOUT.items()))
    # the STEPs the quote register (quote_hands.py) and the anchor FEA (check_real_anchor.py) read
    out = CAD / "STEP" / "real"
    # before the compounds below: a part made a compound's child no longer exports alone
    (out / "revision").mkdir(exist_ok=True)
    for name, part in fixed.items():
        if name.startswith(("power ", "anchor ", "side frame")) or name == "back plate":
            bd.export_step(part, str(out / "revision" / (name.replace(" ", "_") + ".step")))
    shapes = []
    for name, shape in (fixed | bay).items():
        shape.label = name
        shapes.append(shape)
    bd.export_step(bd.Compound(children=shapes), str(out / "power_bay_review.step"))
    frame = bd.Compound(children=list(torso.chest_parts().values()))
    frame.label = "chest"
    bd.export_step(frame, str(out / "chest.step"))


if __name__ == '__main__':
    main()
