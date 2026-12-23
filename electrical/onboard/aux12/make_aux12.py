"""12 V board (P1, 2026-12-23): the DC-DC brick under the board, ten protected 12 V branches on top, and the two MCU
boards standing above it. Writes aux12.kicad_sch, Onboard.kicad_sym, the brick's footprint, the aux12 rows of
../connections.csv and ../parts.csv and aux12.kicad_pcb. The schematic and table writers are ../power/make_power.py's.

    PY=/Applications/KiCad/KiCad.app/Contents/Frameworks/Python.framework/Versions/Current/bin/python3
    $PY make_aux12.py [moves [seed]]    # schematic, tables, board with its placement
    $PY make_aux12.py route             # then, in its own run, the tracks
    $PY check_aux12.py                  # the numbers: branch limits, start-up, input capacitor, bypass distances
    $PY ../route.py fab aux12

56 x 80 mm, seen from above. The Cincon CQB100W-48S12-C (57.9 x 36.8 x 12.7 mm) lies under the left part, pins up into
the board, its base plate on the chest floor. Four M3 screws go through board and brick into the floor. A plain fuse
does not blow behind a 100 W brick that limits its own current: the 12 V would sag and reset the Jetson. So every
branch has a TPS259541 electronic fuse that limits its own current and tries again.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "power"), os.path.join(HERE, "..")]
import make_power as gen  # noqa: E402

gen.HERE, gen.NAME, gen.TITLE, gen.ROOT = HERE, "aux12", "12 V board", "3f0c2f0e-6a5b-5d0e-9a53-0d2a5c1e7b12"
gen.GROUPS[:] = []
group, part, two = gen.group, gen.part, gen.two
C0603, C0805, C1210, R0603 = gen.C0603, gen.C0805, gen.C1210, gen.R0603
FIT = "Connector_Molex:Molex_Micro-Fit_3.0_43650-0200_1x02_P3.00mm_Horizontal"
SHV = "Connector_JST:JST_SH_BM02B-SRSS-TB_1x02-1MP_P1.00mm_Vertical"
SPACER = "Mounting_Wuerth:Mounting_Wuerth_WA-SMSI-M2.5_H10mm_9774100151"
EFUSE = "Package_SON:Texas_DSG0008A_WSON-8-1EP_2x2mm_P0.5mm_EP0.9x1.6mm_ThermalVias"
# net, what, connector, RILM (ohm): the limit is 2000 / RILM + 0.04 A (TPS2595 data sheet, equation 4)
BRANCHES = [("JET", "Jetson carrier", "J2", 487), ("AIRY1", "Airy 1", "J3", 1130), ("AIRY2", "Airy 2", "J4", 1130),
            ("AIRY3", "Airy 3", "J5", 1130), ("SW", "Ethernet switches", "J6", 4420), ("HANDL", "hand L gauge board", "J7", 4420),
            ("HANDR", "hand R gauge board", "J8", 4420), ("MCUL", "MCU L", "J9", 4420), ("MCUR", "MCU R", "J10", 4420),
            ("PDB", "power board logic", "J11", 4420)]
kohm = lambda r: f"{r}R 1%" if r < 1000 else f"{r / 1000:g}k 1%"

group("48 V input")
two("J1", "XT30PW-M from the power board J7", "Connector_AMASS:AMASS_XT30PW-M_1x02_P2.50mm_Horizontal", "GND", "ELEC_IN")
two("C1", "100u 63V EEHZS1J101P", "Capacitor_SMD:CP_Elec_10x12.5", "ELEC_IN", "GND")
two("C2", "4.7u 100V X7R", C1210, "ELEC_IN", "GND")
two("C3", "4.7u 100V X7R", C1210, "ELEC_IN", "GND")
two("C4", "220n 100V X7R", C0805, "ELEC_IN", "GND")

group("DC-DC brick, 12 V 100 W")
part("U1", "CQB100W-48S12-C", "Onboard:CQB100W_QuarterBrick",
     [("1", "+VIN", "ELEC_IN", "power_in"), ("2", "ONOFF", None), ("3", "-VIN", "GND", "power_in"), ("4", "-VOUT", "GND", "power_in"),
      ("5", "-SENSE", "GND", "input"), ("6", "TRIM", None), ("7", "+SENSE", "AUX12", "input"), ("8", "+VOUT", "AUX12", "power_out")])
for i in range(5, 9):
    two(f"C{i}", "22u 25V X7R", C1210, "AUX12", "GND")
two("C9", "1u 25V X7R", C0603, "AUX12", "GND")

group("Enable divider, all branches on above 9.4 V")
two("R1", "100k 1%", R0603, "AUX12", "EN")
two("R2", "14.7k 1%", R0603, "EN", "GND")
two("C10", "100n 16V X7R", C0603, "EN", "GND")

for k, (net, what, j, r) in enumerate(BRANCHES):
    group(f"Branch {k + 1}: {what}")
    part(f"U{11 + k}", "TPS259541DSGR", EFUSE,
         [("1", "dVdt", f"DVDT{k + 1}"), ("2", "EN/UVLO", "EN", "input"), ("3", "IN", "AUX12", "power_in"), ("4", "IN", "AUX12", "passive"),
          ("5", "OUT", f"{net}_12V", "power_out"), ("6", "FLT", None), ("7", "ILM", f"ILM{k + 1}"), ("8", "GND", "GND", "power_in"),
          ("9", "PAD", "GND", "passive")])
    two(f"C{11 + k}", "1u 25V X7R", C0603, "AUX12", "GND")
    two(f"C{21 + k}", "1u 25V X7R", C0603, f"{net}_12V", "GND")
    two(f"C{31 + k}", "10n 50V X7R", C0603, f"DVDT{k + 1}", "GND")
    two(f"R{11 + k}", kohm(r), R0603, f"ILM{k + 1}", "GND")
    two(f"R{21 + k}", "4.7k 1%", R0603, f"{net}_12V", f"LED{k + 1}")
    part(f"D{11 + k}", "LED green 0603", "LED_SMD:LED_0603_1608Metric", [("1", "K", "GND"), ("2", "A", f"LED{k + 1}")])
    part(f"D{21 + k}", "1N5819HW-7-F", "Diode_SMD:D_SOD-123", [("1", "K", f"{net}_12V"), ("2", "A", "GND")])
    two(j, f"{'BM02B-SRSS-TB' if k > 6 else '43650-0200'} {what}", SHV if k > 6 else FIT, f"{net}_12V", "GND")

group("Mounting")
for i in range(1, 7):
    part(f"H{i}", "9774100151 M2.5 x 10 spacer (MCU boards)", SPACER, [("1", "1", "GND")])
for i in (7, 8):
    part(f"H{i}", "M3 standoff", "MountingHole:MountingHole_3.2mm_M3", [], bom=False)
gen.FLAGS = ("GND", "ELEC_IN")
gen.PARTS = [p for _, ps in gen.GROUPS for p in ps]

W, H = 56.0, 80.0
BRICK = (19.9, 40.0)            # its centre, long axis along y
# an electronic-fuse cell, from the chip's centre, 12 V leaving towards +y: ref base -> x, y, rotation
CELL = {"U11": (0, 0, 0), "C11": (-1.8, 2.2, 0), "C21": (1.8, 2.2, 180), "D21": (0.9, 4.35, 180), "C31": (-1.85, -2.2, 180),
        "R11": (1.85, -2.2, 0), "R21": (4.3, 1.75, 90), "D11": (4.3, -1.6, 90)}
IN = [(-3.4, 0.15), (-0.65, 0.15), (-0.65, 0.9), (-1.6, 0.9), (-1.6, 1.35), (-1.75, 1.7), (-1.75, 2.9), (-3.4, 2.9)]
OUT = [(0.65, 0.62), (3.6, 0.62), (3.6, 2.0), (4.8, 2.0), (4.8, 3.0), (3.4, 3.0), (3.4, 5.0), (1.9, 5.0), (1.9, 3.0), (1.75, 2.8), (1.75, 1.0), (0.65, 0.9)]
IN_VIAS = [(-3.0, 0.55), (-2.2, 0.55), (-3.0, 1.35), (-2.2, 1.35)]
CELLS = [(50.3, 25.3, 180), (5.7, 25.3, 180), (23.9, 25.3, 180), (32.7, 25.3, 180), (3.9, 54.7, 0), (12.7, 54.7, 0), (21.5, 54.7, 0),
         (4.0, 32.9, 0), (22.6, 32.9, 0), (31.4, 32.9, 0)]
PLACE = {"J3": (4.2, 8.96, 0), "J4": (15.0, 8.96, 0), "J5": (25.8, 8.96, 0), "J2": (48.9, 8.96, 0),
         "J6": (7.2, 71.04, 180), "J7": (25.7, 71.04, 180), "J8": (36.6, 71.04, 180), "J1": (45.3, 66.86, 180),
         # the MCU boards' holes: L with its CAN edge up, R turned round (../place.py FIX: 11.2,3.4  20.6,28.6  36.6,28.6)
         "H1": (40.6, 10.7, 0), "H2": (15.4, 20.1, 0), "H3": (15.4, 36.1, 0), "H4": (15.4, 69.3, 0), "H5": (40.6, 59.9, 0), "H6": (40.6, 43.9, 0),
         "H7": (52.3, 33.2, 0), "H8": (52.3, 56.0, 0), "U1": (*BRICK, None, "B"), "C1": (49.9, 44.6, 90), "C2": (31.4, 57.6, 270),
         "C3": (34.9, 57.6, 270), "C4": (37.9, 54.1, 270)}
SCREWS = [(BRICK[0] + sx * 13.1, BRICK[1] + sy * 23.6) for sx in (-1, 1) for sy in (-1, 1)]
NEAR = {"C5": "U1.8", "C6": "U1.8", "C7": "U1.8", "C8": "U1.8", "C9": "U1.8",
        "R1": "R2.1", "C10": "R2.1", "J9": "D28.1", "J10": "D29.1", "J11": "D30.1"}
LOOSE = {f"C{i}": 45.0 for i in range(5, 10)}   # the brick filters inside
ELEC = [(44.5, 46.8), (55, 46.8), (55, 62.5), (52.6, 69), (47.8, 69), (47.8, 63.6), (37, 63.6), (37, 60.2), (29.6, 60.2), (29.6, 67), (25.4, 67),
        (25.4, 60.2), (27, 58), (27, 51.8), (44.5, 51.8)]
# tracks under the pours: they keep the router's other tracks from cutting a pour in two. width, points
OUT_TRACKS = [(0.25, (0.95, 0.75), (1.4, 0.75)), (0.3, (1.4, 0.75), (2.575, 1.4)), (0.6, (2.575, 1.4), (2.575, 2.2), (2.55, 4.35)),
              (0.3, (2.575, 2.525), (4.3, 2.525))]
IN_TRACKS = [(0.25, (-0.95, 0.25), (-1.5, 0.25), (-2.2, 0.55)), (0.25, (-0.95, 0.75), (-2.2, 0.75)), (0.5, (-3.0, 0.55), (-2.2, 0.55), (-2.2, 1.35)),
             (0.5, (-3.0, 0.55), (-3.0, 1.35), (-2.2, 1.35)), (0.5, (-2.575, 1.35), (-2.575, 2.2))]
JET_TRACKS = [(1.2, (47.7, 23.1), (47.9, 20), (47.9, 10), (48.9, 8.96))]
ELEC_TRACKS = [(1.0, (49.9, 48.8), (49.9, 66.86)), (0.8, (49.9, 53), (28, 53), (28, 61), (27.52, 65.4)), (0.8, (31.4, 53), (31.4, 56.1)),
               (0.8, (34.9, 53), (34.9, 56.1))]


def at(cell, x, y):
    cx, cy, a = cell
    return (cx + x, cy + y) if a == 0 else (cx - x, cy - y)


def brick():
    """The brick's footprint, as its data sheet draws it (V14, page 2); seen from the base plate, pins down."""
    pads = [(n, -25.4, y, 1.3, 2.2) for n, y in ((1, -7.62), (2, 0), (3, 7.62))]
    pads += [(n, 25.4, y, *((1.8, 2.8) if n in (4, 8) else (1.3, 2.2))) for n, y in ((8, -7.62), (7, -3.81), (6, 0), (5, 3.81), (4, 7.62))]
    box = lambda layer, m, w: (f'(fp_rect(start {-28.95 - m} {-18.4 - m})(end {28.95 + m} {18.4 + m})(stroke(width {w})(type solid))(fill no)'
                               f'(layer "{layer}"))')
    os.makedirs(os.path.join(HERE, "Onboard.pretty"), exist_ok=True)
    open(os.path.join(HERE, "Onboard.pretty", "CQB100W_QuarterBrick.kicad_mod"), "w").write(
        '(footprint "CQB100W_QuarterBrick"(version 20241229)(generator "make_aux12")(layer "F.Cu")'
        '(property "Reference" "REF**"(at 0 -20 0)(layer "F.SilkS")(effects(font(size 1 1)(thickness 0.15))))'
        '(property "Value" "CQB100W"(at 0 20 0)(layer "F.Fab")(effects(font(size 1 1)(thickness 0.15))))(attr through_hole)'
        + box("F.Fab", 0, 0.1) + box("F.CrtYd", 0.1, 0.05) + "".join(
            f'(pad "{n}" thru_hole {"rect" if n == 1 else "circle"}(at {x} {y})(size {d} {d})(drill {h})(layers "*.Cu" "*.Mask"))' for n, x, y, h, d in pads)
        + "".join(f'(pad "" np_thru_hole circle(at {x} {y})(size 3.2 3.2)(drill 3.2)(layers "*.Cu" "*.Mask"))'
                  for x in (-23.6, 23.6) for y in (-13.1, 13.1)) + ")\n")


def rules():
    """aux12.kicad_pro: the power board's rules, with this board's net classes."""
    j = json.load(open(os.path.join(HERE, "..", "power", "power.kicad_pro")))
    j["meta"]["filename"] = "aux12.kicad_pro"
    ns, base = j["net_settings"], j["net_settings"]["classes"][0]
    ns["classes"] = [{**base, "clearance": 0.17}] + [
        {**base, "name": n, "priority": i, "track_width": w, "clearance": 0.17, "via_diameter": v, "via_drill": d}
        for i, (n, w, v, d) in enumerate((("Supply", 0.3, 0.6, 0.3), ("Branch", 0.5, 0.6, 0.3), ("Lidar", 0.8, 0.8, 0.4)))]
    ns["netclass_patterns"] = ([{"netclass": "Supply", "pattern": "/" + n} for n in ("GND", "AUX12", "ELEC_IN")] +
                               [{"netclass": "Lidar" if r == 1130 else "Branch", "pattern": f"/{n}_12V"} for n, _, _, r in BRANCHES])
    # by intent: spacer and screw holes stand over the brick on the other side; the board house clips silk at the edge
    j["board"]["design_settings"].setdefault("rule_severities", {}).update(npth_inside_courtyard="ignore", silk_edge_clearance="ignore")
    json.dump(j, open(os.path.join(HERE, "aux12.kicad_pro"), "w"), indent=2)
    open(os.path.join(HERE, "aux12.kicad_dru"), "w").write('''(version 1)
# the Wuerth spacer's solder ring reaches its own hole (their footprint)
(rule "spacer ring" (constraint hole_clearance (min 0mm)) (condition "A.memberOfFootprint('H?') && B.memberOfFootprint('H?')"))
''')


def write_pcb(moves, first):
    import pcbnew
    import place
    mm = pcbnew.FromMM
    where = {**PLACE}
    for k, cell in enumerate(CELLS):
        for r, (x, y, a) in CELL.items():
            where[f"{r[0]}{int(r[1:]) + k}"] = (*at(cell, x, y), a + cell[2])
    b, net = gen.start(W, H, {r: v for r, v in where.items() if r != "U1"})
    u = b.FindFootprintByReference("U1")
    u.SetPosition(pcbnew.VECTOR2I(mm(BRICK[0]), mm(BRICK[1])))
    u.Flip(u.GetPosition(), pcbnew.FLIP_DIRECTION_LEFT_RIGHT)
    pos = lambda n: tuple(round(pcbnew.ToMM(v), 2) for v in next(p for p in u.Pads() if p.GetNumber() == n).GetPosition())
    for a in range(0, 360, 90):
        u.SetOrientationDegrees(a)
        if pos("1") == (27.52, 65.4):
            break
    assert (pos("1"), pos("3"), pos("8"), pos("4")) == ((27.52, 65.4), (12.28, 65.4), (27.52, 14.6), (12.28, 14.6))
    gen.add_vias(b, [("AUX12", *at(c, x, y), 0.6, 0.3) for c in CELLS for x, y in IN_VIAS])

    def tracks(name, runs, cell=(0, 0, 0)):
        for w, *pts in runs:
            pts = [at(cell, *p) for p in pts]
            for p, q in zip(pts, pts[1:]):
                t = pcbnew.PCB_TRACK(b)
                t.SetStart(pcbnew.VECTOR2I(mm(p[0]), mm(p[1])))
                t.SetEnd(pcbnew.VECTOR2I(mm(q[0]), mm(q[1])))
                t.SetWidth(mm(w))
                t.SetLayer(pcbnew.F_Cu)
                t.SetNet(net(name))
                b.Add(t)
    for cell, (n, *_) in zip(CELLS, BRANCHES):
        tracks("AUX12", IN_TRACKS, cell)
        tracks(n + "_12V", OUT_TRACKS, cell)
    tracks("JET_12V", JET_TRACKS)
    tracks("ELEC_IN", ELEC_TRACKS)
    holes = [(3, x - 3.4, y - 3.4, x + 3.4, y + 3.4) for x, y in SCREWS]
    pins = [(1, x - 1.5, y - 1.5, x + 1.5, y + 1.5) for x, y in (pos(str(n)) for n in range(1, 9))]
    # the brick is on the back, its pins and screws come through: the front keeps clear of those, the back stays bare
    cost = place.solve(b, NEAR, set(where), holes + pins + [(2, 0, 0, W, H)], moves=moves, first=first, gap=0.2,
                       weight={"GND": 0, "AUX12": 0.1, "EN": 0.3, "ELEC_IN": 0.5}, loose=LOOSE)
    print("overlap, cost", cost)
    for f in b.GetFootprints():
        for t in (f.Reference(), f.Value()):
            t.SetLayer(pcbnew.B_Fab if f.IsFlipped() else pcbnew.F_Fab)

    for (n, _, j, _), y in zip(BRANCHES, (11.7, 11.7, 11.7, 11.7, 68.6, 68.6, 68.6, 44.9, 44.9, 44.9)):    # which 12 V goes where
        f = b.FindFootprintByReference(j)
        x = f.GetCourtyard(pcbnew.F_CrtYd).BBox().GetCenter().x
        t = pcbnew.PCB_TEXT(b)
        t.SetText(n)
        t.SetLayer(pcbnew.F_SilkS)
        t.SetTextSize(pcbnew.VECTOR2I(mm(1), mm(1)))
        t.SetTextThickness(mm(0.15))
        t.SetPosition(pcbnew.VECTOR2I(x + (mm(-2.6) if n in ("SW", "AIRY2") else 0), mm(y)))
        b.Add(t)

    def zone(name, layers, prio, poly, clear=0.25):
        for layer in layers:
            z = pcbnew.ZONE(b)
            z.SetLayer(b.GetLayerID(layer))
            z.SetMinThickness(mm(0.2))
            if name:
                z.SetNet(net(name))
                z.SetAssignedPriority(prio)
                z.SetLocalClearance(mm(clear))
                z.SetPadConnection(pcbnew.ZONE_CONNECTION_FULL if prio else pcbnew.ZONE_CONNECTION_THT_THERMAL)
                z.SetThermalReliefGap(mm(0.25))
                z.SetThermalReliefSpokeWidth(mm(0.6))
                z.SetIslandRemovalMode(pcbnew.ISLAND_REMOVAL_MODE_ALWAYS)
            else:                                    # no copper: a screw head that ties the pack's minus to the chest
                z.SetIsRuleArea(True)
                z.SetDoNotAllowTracks(True)
                z.SetDoNotAllowVias(True)
                z.SetDoNotAllowZoneFills(True)
                z.SetDoNotAllowPads(False)
                z.SetDoNotAllowFootprints(False)
            gen.outline(z, poly)
            b.Add(z)
    all_ = [(0.5, 0.5), (W - 0.5, 0.5), (W - 0.5, H - 0.5), (0.5, H - 0.5)]
    for cell, (n, *_) in zip(CELLS, BRANCHES):
        zone("AUX12", ["F.Cu"], 3, [at(cell, *p) for p in IN], 0.17)
        zone(n + "_12V", ["F.Cu"], 3, [at(cell, *p) for p in OUT], 0.17)
    zone("JET_12V", ["F.Cu"], 4, [(46.7, 8), (49.7, 8), (49.7, 20), (48.55, 22), (48.55, 24.4), (46.7, 24.4)])
    zone("ELEC_IN", ["F.Cu", "B.Cu"], 2, ELEC, 0.4)
    zone("GND", ["In1.Cu", "F.Cu", "B.Cu"], 0, all_)
    zone("AUX12", ["In2.Cu"], 1, all_)
    for x, y in SCREWS:
        zone(None, ["F.Cu", "B.Cu"], 0, [(x - 3.1, y - 3.1), (x + 3.1, y - 3.1), (x + 3.1, y + 3.1), (x - 3.1, y + 3.1)])
    b.RemoveUnusedNets(None)
    gen.fill(b)
    b.Save(os.path.join(HERE, "aux12.kicad_pcb"))
    return cost[0] > 0


def route():
    import pcbnew
    import route as router
    path = os.path.join(HERE, "aux12.kicad_pcb")
    b = pcbnew.LoadBoard(path)
    gen.fill(b)
    joined = {f"U{11 + k}.{p}" for k in range(10) for p in (3, 4, 5, 9)}
    joined |= {f"{r}{n + k}.1" for k in range(10) for r, n in (("C", 11), ("R", 21), ("D", 21))}      # C21.. pad 1 leads to the connector
    left = router.run(b, {"GND": ["In1.Cu"], "AUX12": ["In2.Cu"]}, ("F.Cu", "B.Cu"), skip=["/JET_12V", "/ELEC_IN"], grid=0.1, via_cost=3.0,
                      joined=joined)
    gen.fill(b)
    router.stitch(b, step=2.5, dia=0.6, drill=0.3, layers=("F.Cu", "In1.Cu", "B.Cu"))
    gen.fill(b)
    b.Save(path)
    return left


if __name__ == "__main__":
    if sys.argv[1:2] == ["route"]:
        raise SystemExit(1 if route() else 0)
    brick()
    rules()
    gen.write_sch()
    gen.write_tables()
    raise SystemExit(write_pcb(float((sys.argv[1:] or [1e7])[0]), int((sys.argv[2:] or [1])[0])))
