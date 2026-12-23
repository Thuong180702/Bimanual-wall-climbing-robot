"""Places a board's parts with place.cpp: every bypass capacitor at the pin it serves, short nets, no overlaps.

    PY=/Applications/KiCad/KiCad.app/Contents/Frameworks/Python.framework/Versions/Current/bin/python3
    $PY place.py controller             # then: $PY route.py controller
    $PY place.py controller 3e7 7       # more moves, other random starts (7..12)
    $PY place.py check controller ...   # how far each bypass part is from its pin (DRC does not look at this)

2026-12-23: the boards passed DRC with bypass capacitors 5-36 mm from their pins. Connectors, soldered leads and mounting
holes stay where the harness and the CAD want them; everything else is free, on both sides.
"""
import json
import os
import subprocess
import sys
import tempfile

import pcbnew

HERE = os.path.dirname(os.path.abspath(__file__))
mm, to = pcbnew.FromMM, pcbnew.ToMM
LIMIT = 4.0     # mm, pad centre to pad centre: a bypass part further out than this fails the check

BUCK = {"C2": "U1.2", "C3": "U1.10", "C1": "U1.10 U1.2", "C5": "U1.5", "C4": "U1.4", "L1": "U1.12", "R1": "U1.7", "R2": "U1.7", "C9": "U1.7"}
G0 = {**BUCK, "C10": "U2.1", "C11": "U2.5", "C12": "U3.4", "C13": "U3.4", "C14": "U3.4", "C15": "U3.6", "C16": "Y1.4", "Y1": "U3.2",
      "C17": "U4.3", "C18": "U4.5"}
# bypass part -> the pin(s) it serves: its first pad goes there, its ground pad to that chip's nearest ground pin
NEAR = {
    "controller": {**BUCK, "C10": "U2.1", "C11": "U2.5", "C31": "U4.3", "C32": "U4.5", "C33": "U5.3", "C34": "U5.5", "C35": "U6.3",
                   "C36": "U6.5", "C12": "U3.71", "C13": "U3.106", "C28": "U3.33", "C29": "U3.25", "C30": "Y1.4", "Y1": "U3.23", "C37": "Y2.4",
                   "Y2": "U7.5", **{f"C{14 + i}": f"U3.{p}" for i, p in enumerate((6, 17, 30, 33, 39, 52, 62, 72, 84, 95, 108, 121, 131, 144))},
                   "C38": "U7.6", "C39": "U7.6", "C40": "U7.1", "C41": "U7.9", "C42": "U7.19", "R4": "U7.24",
                   "R7": "U7.21", "R8": "U7.20", "R9": "U7.23", "R10": "U7.22", "R13": "J1.1", "R14": "J2.1", "R15": "J3.1"},
    "gauge": {**G0, "C19": "U5.12", "C20": "U5.13", "C21": "U5.11", "C22": "U5.7", "C23": "U6.1", "R14": "Q1.4"},
    "wrist": {**G0, "C19": "J2.1", "C20": "J3.1", "C21": "J4.1"},
    "ankle": {**G0, "C19": "U5.1", "C20": "J2.1", "C21": "U6.1", "C22": "J3.1", "R4": "U5.8", "R5": "U6.8"},
}
# bulk capacitors may sit further out (mm)
GAP = {"gauge": 0.03}      # mm between courtyards; the gauge board is the fullest
LOOSE = {"C1": 6.0, "C14": 6.0, "C28": 7.0}
WEIGHT = {"SW": 4, "BOOT": 3, "FB": 3, "HSE": 2, "ETH_CLK": 2, "ETH_TP": 2, "ETH_TN": 2, "ETH_RP": 2, "ETH_RN": 2, "3V3": 0.15, "5V": 0.4,
          "AUX12_KEEP": 0.5, "FUSED_MOTOR_V": 0.5, "NRST": 0.4, "SWDIO": 0.3, "SWCLK": 0.3, "GND": 0}
# controller, 40 x 32 (2026-12-23, was 40 x 50 with a third of it bare): ref -> x, y, rotation
SIZE = {"controller": (40.0, 32.0)}
FIX = {"controller": {"J3": (3.9, 3.85, 180), "J2": (3.85, 10.7, -90), "J1": (3.85, 17.6, -90), "J4": (4.25, 28.1, 0), "J5": (12.9, 28.1, 0),
                      "U3": (27.1, 12.2, 0), "W1": (26.9, 29.9, 0), "W2": (30.3, 29.9, 0),
                      "H1": (11.2, 3.4, 0), "H2": (20.6, 28.6, 0), "H3": (36.6, 28.6, 0)}}


def lands(name):
    """edge strips the holder grips (edge-lands.csv), no part there"""
    b, out = [r.strip().split(",") for r in open(os.path.join(HERE, "edge-lands.csv"))][1:], []
    return [(e, float(a), float(c), float(d) + float(m)) for n, e, a, c, d, m in b if n == name and name not in SIZE]


def gnd_pads(f):
    return [i for i, p in enumerate(f.Pads()) if p.GetNetname() == "/GND"]


def solve(b, near, fixed, keep=(), moves=6e6, first=1, seeds=6, gap=0.1, edge=0.3, weight=WEIGHT, loose=LOOSE):
    """Anneal every footprint of b not in fixed (or its pads' position if fixed); returns the cost."""
    exe, src = os.path.join(tempfile.gettempdir(), "onboard-placer"), os.path.join(HERE, "place.cpp")
    if not os.path.exists(exe) or os.path.getmtime(exe) < os.path.getmtime(src):
        subprocess.run(["clang++", "-O3", "-std=c++17", src, "-o", exe], check=True)
    box = b.GetBoardEdgesBoundingBox()
    x0, y0 = to(box.GetLeft()) + 0.05, to(box.GetTop()) + 0.05
    w, h = to(box.GetWidth()) - 0.1, to(box.GetHeight()) - 0.1
    fs = list(b.GetFootprints())
    nets = sorted({p.GetNetname() for f in fs for p in f.Pads() if p.GetNetname() and "unconnected" not in p.GetNetname()})
    at, out, pads = {n: i for i, n in enumerate(nets)}, [], {}
    for f in fs:
        ref, back, pos = f.GetReference(), f.IsFlipped(), f.GetPosition()
        fx = ref in fixed
        if fx:                                       # as it lies: rotation 0, side by the flag, offsets un-mirrored
            c = f.GetCourtyard(pcbnew.B_CrtYd if back else pcbnew.F_CrtYd).BBox()
            m = -1 if back else 1
        else:                                        # its own frame: front, unrotated
            if back:
                f.Flip(pos, pcbnew.FLIP_DIRECTION_LEFT_RIGHT)
            f.SetOrientationDegrees(0)
            c, m = f.GetCourtyard(pcbnew.F_CrtYd).BBox(), 1
        if c.GetWidth() < mm(0.2):                   # no courtyard drawn (solder leads, holes)
            c = f.GetBoundingBox(False)
        pl = [(m * to(p.GetPosition().x - pos.x), to(p.GetPosition().y - pos.y), at.get(p.GetNetname(), -1), round(to(max(p.GetBoundingBox().GetWidth(), p.GetBoundingBox().GetHeight())) / 2 + 0.3, 2) if p.GetDrillSize().x else 0)
              for p in f.Pads()]
        xs = sorted((m * to(c.GetLeft() - pos.x), m * to(c.GetRight() - pos.x)))
        pads[ref] = f
        out.append(f"{ref} {int(fx)} 3 {xs[0]:.3f} {to(c.GetTop() - pos.y):.3f} {xs[1]:.3f} {to(c.GetBottom() - pos.y):.3f} "
                   f"{to(pos.x) - x0:.3f} {to(pos.y) - y0:.3f} 0 {int(back and fx)} {len(pl)} " + " ".join(f"{x:.3f} {y:.3f} {n} {t}" for x, y, n, t in pl))
    idx, pairs = {f.GetReference(): i for i, f in enumerate(fs)}, []
    for a, targets in near.items():
        for t in targets.split():
            r, pin = t.split(".")
            fa, fb = pads[a], pads[r]
            na = {p.GetNetname() for p in fa.Pads()}
            pb = [i for i, p in enumerate(fb.Pads()) if p.GetNumber() == pin]
            net = list(fb.Pads())[pb[0]].GetNetname()
            assert net in na, (a, t, net, na)
            pa = [p.GetNetname() for p in fa.Pads()].index(net)
            k = (0.6 if a in loose else 3.0) if a[0] == "C" else 1.0
            pairs.append(f"{idx[a]} {pa} {idx[r]} {k} {len(pb)} " + " ".join(map(str, pb)))
            if a[0] == "C" and "/GND" in na and gnd_pads(fb):
                g = gnd_pads(fb)
                pairs.append(f"{idx[a]} {gnd_pads(fa)[0]} {idx[r]} {k * 0.4} {len(g)} " + " ".join(map(str, g)))
    head = [f"{w} {h} {edge} {gap} {len(fs)} {len(nets)} {len(pairs)} {len(keep)}", " ".join(str(weight.get(n[1:], 1)) for n in nets)]
    text = "\n".join(head + out + pairs + [" ".join(map(str, k)) for k in keep]) + "\n"
    runs = [subprocess.Popen([exe, str(s), str(moves)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) for s in range(first, first + seeds)]
    for r in runs:
        r.stdin.write(text)
        r.stdin.close()
    res = [r.stdout.read().splitlines() for r in runs]
    key = lambda r: (round(float(r[0].split()[2]), 2), float(r[0].split()[1]))
    print("cost, overlap per run:", [r[0][5:] for r in res])
    best = min(res, key=key)
    for line in best[1:]:
        ref, x, y, rot, side, over = line.split()
        if float(over) > 0:
            print("  overlaps:", ref, over)
        f = pads[ref]
        f.SetOrientationDegrees(90 * int(rot))
        f.SetPosition(pcbnew.VECTOR2I(mm(float(x) + x0), mm(float(y) + y0)))
        if side == "1":
            f.Flip(f.GetPosition(), pcbnew.FLIP_DIRECTION_LEFT_RIGHT)
    return key(best)


def check(b, near, loose=LOOSE):
    """bypass parts too far from their pin: [(part, pin, mm)]"""
    fs, bad, worst = {f.GetReference(): f for f in b.GetFootprints()}, [], 0
    for a, targets in near.items():
        if a[0] != "C":
            continue
        d = []
        for t in targets.split():
            r, pin = t.split(".")
            for p in fs[r].Pads():
                if p.GetNumber() == pin:
                    d += [to((q.GetPosition() - p.GetPosition()).EuclideanNorm()) for q in fs[a].Pads() if q.GetNetname() == p.GetNetname()]
        worst = max(worst, min(d))
        if min(d) > loose.get(a, LIMIT):
            bad.append((a, targets, round(min(d), 1)))
    print(f"bypass parts: {sum(a[0] == 'C' for a in near)}, farthest {worst:.1f} mm, too far:", bad or "none")
    return bad


def outline(b, w, h):
    box = b.GetBoardEdgesBoundingBox()
    x, y = box.GetLeft() + mm(0.05), box.GetTop() + mm(0.05)
    for d in [d for d in b.GetDrawings() if d.GetLayer() == pcbnew.Edge_Cuts]:
        b.Delete(d)
    pts = [(x, y), (x + mm(w), y), (x + mm(w), y + mm(h)), (x, y + mm(h))]
    for p, q in zip(pts, pts[1:] + pts[:1]):
        s = pcbnew.PCB_SHAPE(b)
        s.SetShape(pcbnew.SHAPE_T_SEGMENT)
        s.SetStart(pcbnew.VECTOR2I(*p))
        s.SetEnd(pcbnew.VECTOR2I(*q))
        s.SetLayer(pcbnew.Edge_Cuts)
        s.SetWidth(mm(0.1))
        b.Add(s)
    return x, y


def main(name, moves, first=1):
    path = os.path.join(HERE, name, f"{name}.kicad_pcb")
    b = pcbnew.LoadBoard(path)
    for t in list(b.GetTracks()) + list(b.Zones()):
        b.Delete(t)
    fix = FIX.get(name, {})
    if name in SIZE:
        holes = [r for r in fix if r[0] == "H" and not b.FindFootprintByReference(r)]
        io = pcbnew.PCB_IO_MGR.FindPlugin(pcbnew.PCB_IO_MGR.KICAD_SEXP)
        for r in holes:
            f = io.FootprintLoad("/Applications/KiCad/KiCad.app/Contents/SharedSupport/footprints/MountingHole.pretty", "MountingHole_2.7mm_M2.5")
            f.SetFPIDAsString("MountingHole:MountingHole_2.7mm_M2.5")
            f.SetReference(r)
            f.SetValue("M2.5 standoff")
            f.SetExcludedFromBOM(True)
            b.Add(f)
        x, y = outline(b, *SIZE[name])
        for r, (px, py, a) in fix.items():
            f = b.FindFootprintByReference(r)
            f.SetOrientationDegrees(a)
            f.SetPosition(pcbnew.VECTOR2I(x + mm(px), y + mm(py)))
    fixed = set(fix) or {f.GetReference() for f in b.GetFootprints() if f.GetReference()[0] == "J"}
    w, h = (to(v) - 0.1 for v in (b.GetBoardEdgesBoundingBox().GetWidth(), b.GetBoardEdgesBoundingBox().GetHeight()))
    keep = [{"x0": (3, 0, a, d, c), "xmax": (3, w - d, a, w, c), "ymax": (3, a, h - d, c, h)}[e] for e, a, c, d in lands(name)]
    for r, (px, py, _) in fix.items():
        if r[0] == "H":
            keep.append((3, px - 2.75, py - 2.75, px + 2.75, py + 2.75))     # the standoff and the screw head
    cost = solve(b, NEAR[name], fixed, keep, moves, first, gap=GAP.get(name, 0.1))
    for f in b.GetFootprints():
        for t in (f.Reference(), f.Value()):
            t.SetLayer(pcbnew.B_Fab if f.IsFlipped() else pcbnew.F_Fab)
    b.Save(path)
    print(name, "overlap, cost", cost)
    return check(b, NEAR[name]) or cost[0] > 0


if __name__ == "__main__":
    if sys.argv[1] == "check":
        raise SystemExit(any([check(pcbnew.LoadBoard(os.path.join(HERE, n, f"{n}.kicad_pcb")), NEAR[n]) for n in sys.argv[2:]]))
    raise SystemExit(1 if main(sys.argv[1], float((sys.argv[2:] or [1.5e7])[0]), int((sys.argv[3:] or [1])[0])) else 0)
