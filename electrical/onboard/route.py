"""Routes a KiCad board with router.cpp (our own grid router: no Freerouting, no Java).

    PY=/Applications/KiCad/KiCad.app/Contents/Frameworks/Python.framework/Versions/Current/bin/python3
    $PY route.py controller             # one of the small six-layer boards: planes, tracks, pours, stitching vias
    $PY route.py fab controller power   # their files for the board house, in <board>/fab/
    (the power board calls run() from power/make_power.py route)

The small boards: In1 and In4 are unbroken GND planes, tracks run on F, In2, In3 and B, GND fills what is left of
those. Supply nets get the Power net class (0.2 mm). Placement is not touched.
"""
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

import pcbnew

HERE = os.path.dirname(os.path.abspath(__file__))
mm, to = pcbnew.FromMM, pcbnew.ToMM
POWER = ["GND", "3V3", "5V", "AUX12_KEEP", "FUSED_MOTOR_V", "SW", "BOOT", "BUCK_VCC", "COIL_SUPPLY_SW", "COIL_LOW",
         "CHASSIS", "PHY_CORE", "VCAP71", "VCAP106"]


def run(b, planes, free=(), via_cost=1.2, iters=60, skip=(), grid=0.05, joined=()):
    """Route b in place. planes: {net: [layers]} joined by vias into those layers' fills; free: layers tracks may
    use; skip: nets their pours join (obstacles only); joined: pins ("U1.3") a local pour joins already."""
    exe = os.path.join(tempfile.gettempdir(), "onboard-router")
    src = os.path.join(HERE, "router.cpp")
    if not os.path.exists(exe) or os.path.getmtime(exe) < os.path.getmtime(src):
        subprocess.run(["clang++", "-O3", "-std=c++17", src, "-o", exe], check=True)
    box = b.GetBoardEdgesBoundingBox()
    x0, y0 = to(box.GetLeft()) + 0.05, to(box.GetTop()) + 0.05    # half the 0.1 mm edge line
    x0, y0 = round(x0, 1), round(y0, 1)
    w, h = round(to(box.GetRight()) - x0, 1), round(to(box.GetBottom()) - y0, 1)
    cu = [l for l in b.GetEnabledLayers().CuStack()]
    at = {l: i for i, l in enumerate(cu)}
    nets = sorted({p.GetNetname() for p in b.GetPads() if p.GetNetname()})
    idx = {n: i for i, n in enumerate(nets)}
    cls = {}
    for n in nets:
        c = b.FindNet(n).GetNetClassSlow()
        cls[n] = tuple(round(to(v), 3) for v in (c.GetTrackWidth(), c.GetClearance(), c.GetViaDiameter(), c.GetViaDrill()))
    classes = sorted(set(cls.values()))
    out = [f"{grid} {w} {h} {to(b.GetDesignSettings().m_CopperEdgeClearance)} {len(cu)} {len(classes)} {via_cost} {iters}"]
    out += [" ".join(map(str, c)) for c in classes]
    out.append(" ".join("1" if b.GetLayerName(l) in free else "0" for l in cu))
    out.append(f"{len(nets)} " + " ".join(str(classes.index(cls[n])) for n in nets))

    def poly(chain):
        pts = [chain.CPoint(i) for i in range(chain.PointCount())]
        return f"{len(pts)} " + " ".join(f"{to(p.x) - x0:.4f} {to(p.y) - y0:.4f}" for p in pts)

    def shape(item, layer):
        s = pcbnew.SHAPE_POLY_SET()
        item.TransformShapeToPolygon(s, layer, 0, mm(0.005), pcbnew.ERROR_OUTSIDE)
        return [poly(s.Outline(i)) for i in range(s.OutlineCount())]

    inpad = {}                                                  # vias placed in pads by hand
    for t in b.GetTracks():
        if t.Type() == pcbnew.PCB_VIA_T:
            inpad.setdefault(t.GetNetname(), []).append(t.GetPosition())
    pins = []
    for f in b.GetFootprints():
        for p in f.Pads():
            n, d = p.GetNetname(), p.GetDrillSize().x
            size = min(to(p.GetBoundingBox().GetWidth()), to(p.GetBoundingBox().GetHeight()))
            sh = [(at[l], q) for l in cu if p.IsOnLayer(l) for q in shape(p, l)]
            for l, q in sh:
                out.append(f"C {idx.get(n, -1)} {l} {int(size >= 1.6 and not d and p.GetAttribute() == pcbnew.PAD_ATTRIB_SMD)} {q}")
            if d:
                out.append(f"H {to(p.GetPosition().x) - x0:.4f} {to(p.GetPosition().y) - y0:.4f} {to(max(d, p.GetDrillSize().y))}")
            if n[1:] in planes and (d or any(p.GetBoundingBox().Contains(v) for v in inpad.get(n, []))):
                continue                                       # already in its plane
            if n and n not in skip and sh and f"{f.GetReference()}.{p.GetNumber()}" not in joined:
                pins.append((f"{f.GetReference()}.{p.GetNumber()}", n, sh))
    pins = [p for p in pins if not p[1].startswith("unconnected-")]
    for t in b.GetTracks():
        n = t.GetNetname()
        via = t.Type() == pcbnew.PCB_VIA_T
        sh = [(at[l], q) for l in cu if t.IsOnLayer(l) for q in shape(t, l)]
        out += [f"C {idx.get(n, -1)} {l} 0 {q}" for l, q in sh]
        if via:
            out.append(f"H {to(t.GetPosition().x) - x0:.4f} {to(t.GetPosition().y) - y0:.4f} {to(t.GetDrillValue())}")
    for z in b.Zones():
        o = z.Outline()
        if z.GetIsRuleArea():
            for l in cu:
                if z.IsOnLayer(l) and z.GetDoNotAllowTracks():
                    out.append(f"K {at[l]} {poly(o.Outline(0))}")
            if z.GetDoNotAllowVias():
                out.append(f"KV {poly(o.Outline(0))}")
        elif z.GetNetname()[1:] in planes:
            for l in cu:
                if z.IsOnLayer(l) and b.GetLayerName(l) in planes[z.GetNetname()[1:]]:
                    fl = z.GetFilledPolysList(l)               # fractured: one outline per island, holes slit in
                    out += [f"Z {idx[z.GetNetname()]} {poly(fl.Outline(i))}" for i in range(fl.OutlineCount())]
    out += [f"P {idx[n]} {len(sh)} " + " ".join(f"{l} {q}" for l, q in sh) for _, n, sh in pins]
    r = subprocess.run([exe], input="\n".join(out) + "\nEND\n", text=True, stdout=subprocess.PIPE, check=True)
    count, left = {}, []
    for line in r.stdout.splitlines():
        k, n, *v = line.split()
        name = nets[int(n)]
        tw, _, vd, vh = cls[name]
        if k == "F":
            left.append([p[0] for p in pins if p[1] == name][int(v[0])] + " " + name)
            continue
        if k == "T":
            t = pcbnew.PCB_TRACK(b)
            xa, ya, xb, yb = map(float, v[1:])
            t.SetStart(pcbnew.VECTOR2I(mm(xa + x0), mm(ya + y0)))
            t.SetEnd(pcbnew.VECTOR2I(mm(xb + x0), mm(yb + y0)))
            t.SetLayer(cu[int(v[0])])
            t.SetWidth(mm(tw))
        else:
            t = pcbnew.PCB_VIA(b)
            t.SetPosition(pcbnew.VECTOR2I(mm(float(v[0]) + x0), mm(float(v[1]) + y0)))
            t.SetWidth(mm(vd))
            t.SetDrill(mm(vh))
        t.SetNet(b.FindNet(name))
        b.Add(t)
        count[k] = count.get(k, 0) + 1
    print("tracks", count.get("T", 0), "vias", count.get("V", 0), "not joined:", left or "none")
    return left


def fill(b):
    b.BuildConnectivity()               # else the island removal works from stale connections
    pcbnew.ZONE_FILLER(b).Fill(b.Zones())


def small(name):
    path = os.path.join(HERE, name, f"{name}.kicad_pcb")
    pro = os.path.join(HERE, name, f"{name}.kicad_pro")
    j = json.load(open(pro))
    ns = j["net_settings"]
    if not any(c["name"] == "Power" for c in ns["classes"]):
        ns["classes"].append({**ns["classes"][0], "name": "Power", "track_width": 0.2, "priority": 0})
        ns["netclass_patterns"] = [{"netclass": "Power", "pattern": "/" + n} for n in POWER]
        j["board"]["design_settings"]["rules"]["min_resolved_spokes"] = 1   # soldered leads: In1 and In4 hold them too
        json.dump(j, open(pro, "w"), indent=2)
    b = pcbnew.LoadBoard(path)
    box = b.GetBoardEdgesBoundingBox()
    for t in list(b.GetTracks()) + list(b.Zones()):
        b.Delete(t)
    m = mm(0.55)
    rect = [(box.GetLeft() + m, box.GetTop() + m), (box.GetRight() - m, box.GetTop() + m),
            (box.GetRight() - m, box.GetBottom() - m), (box.GetLeft() + m, box.GetBottom() - m)]
    for layer in ("In1.Cu", "In4.Cu", "F.Cu", "In2.Cu", "In3.Cu", "B.Cu"):
        z = pcbnew.ZONE(b)
        z.SetLayer(b.GetLayerID(layer))
        z.SetNet(b.FindNet("/GND"))
        z.SetMinThickness(mm(0.2))
        z.SetLocalClearance(mm(0.2))
        z.SetPadConnection(pcbnew.ZONE_CONNECTION_THT_THERMAL)
        z.SetThermalReliefGap(mm(0.2))
        z.SetThermalReliefSpokeWidth(mm(0.3))
        z.SetIslandRemovalMode(pcbnew.ISLAND_REMOVAL_MODE_ALWAYS)
        z.Outline().NewOutline()
        for x, y in rect:
            z.Outline().Append(x, y)
        b.Add(z)
    fill(b)
    left = run(b, {"GND": ["In1.Cu"]}, ("F.Cu", "In2.Cu", "In3.Cu", "B.Cu"))
    fill(b)
    stitch(b)
    fill(b)
    b.Save(path)
    return left


def stitch(b, step=2.0, dia=0.45, drill=0.2, layers=None):
    """GND vias where the GND fills of all layers (or those named) have room, so the outer pours follow the planes."""
    cu = [l for l in b.GetEnabledLayers().CuStack() if not layers or b.GetLayerName(l) in layers]
    fills = {l: [z.GetFilledPolysList(l) for z in b.Zones() if z.IsOnLayer(l) and z.GetNetname() == "/GND"] for l in cu}
    holes = [(v.GetPosition(), v.GetDrillValue()) for v in b.GetTracks() if v.Type() == pcbnew.PCB_VIA_T]
    holes += [(p.GetPosition(), max(p.GetDrillSize().x, p.GetDrillSize().y)) for p in b.GetPads() if p.GetDrillSize().x]
    pads = [p.GetBoundingBox() for p in b.GetPads()]
    r = dia / 2 + 0.05
    ring = [(math.cos(a * math.pi / 4) * r, math.sin(a * math.pi / 4) * r) for a in range(8)] + [(0, 0)]
    box, n = b.GetBoardEdgesBoundingBox(), 0
    y = box.GetTop() + mm(1.0)
    while y < box.GetBottom() - mm(0.9):
        x = box.GetLeft() + mm(1.0)
        while x < box.GetRight() - mm(0.9):
            pts = [pcbnew.VECTOR2I(x + mm(dx), y + mm(dy)) for dx, dy in ring]
            if all(any(all(f.Contains(q) for q in pts) for f in fills[l]) for l in cu) and \
                    all((pts[-1] - h).EuclideanNorm() > mm(drill / 2 + 0.26) + d / 2 for h, d in holes) and \
                    not any(bb.Contains(q) for bb in pads for q in pts):
                v = pcbnew.PCB_VIA(b)
                v.SetPosition(pts[-1])
                v.SetWidth(mm(dia))
                v.SetDrill(mm(drill))
                v.SetNet(b.FindNet("/GND"))
                b.Add(v)
                n += 1
                holes.append((pts[-1], mm(drill)))
            x += mm(step)
        y += mm(step)
    print("stitching vias", n)


def fab(name):
    """<name>/fab: Gerbers + Excellon drill (and their zip), BOM, pick-and-place."""
    cli, out = "/Applications/KiCad/KiCad.app/Contents/MacOS/kicad-cli", os.path.join(HERE, name, "fab")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(os.path.join(out, "gerber"))
    pcb, sch = (os.path.join(HERE, name, f"{name}.kicad_{k}") for k in ("pcb", "sch"))
    inner = ",".join(f"In{i}.Cu" for i in range(1, 3 if name in ("power", "aux12") else 5))
    layers = f"F.Cu,{inner},B.Cu,F.Paste,B.Paste,F.Silkscreen,B.Silkscreen,F.Mask,B.Mask,Edge.Cuts"
    for cmd in (["pcb", "export", "gerbers", "--layers", layers, "--subtract-soldermask", "-o", out + "/gerber/", pcb],
                ["pcb", "export", "drill", "--format", "excellon", "--excellon-separate-th", "--generate-map",
                 "--map-format", "pdf", "-o", out + "/gerber/", pcb],
                ["pcb", "export", "pos", "--format", "csv", "--units", "mm", "--side", "both", "--exclude-dnp",
                 "-o", f"{out}/{name}-pos.csv", pcb],
                ["pcb", "export", "pdf", "--layers", "F.Fab,F.Courtyard,Edge.Cuts", "--mode-single",
                 "-o", f"{out}/{name}-assembly-top.pdf", pcb],
                ["pcb", "export", "pdf", "--layers", "B.Fab,B.Courtyard,Edge.Cuts", "--mode-single", "--mirror",
                 "-o", f"{out}/{name}-assembly-bottom.pdf", pcb],
                ["sch", "export", "bom", "--fields", "Reference,Value,Footprint,QUANTITY", "--labels",
                 "Refs,Value,Footprint,Qty", "--group-by", "Value,Footprint", "-o", f"{out}/{name}-bom.csv", sch]):
        subprocess.run([cli, *cmd], check=True, stdout=subprocess.DEVNULL)
    shutil.make_archive(f"{out}/{name}-gerber", "zip", out + "/gerber")


if __name__ == "__main__":
    if sys.argv[1] == "fab":
        for n in sys.argv[2:]:
            fab(n)
        raise SystemExit
    raise SystemExit(1 if small(sys.argv[1]) else 0)
