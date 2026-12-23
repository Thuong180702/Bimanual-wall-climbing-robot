"""The 12 V board's numbers, from its own tables and layout: fails if one is out of bounds. Run with KiCad's python."""
import csv
import os
import re
import sys

import pcbnew

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import place  # noqa: E402

val = {r[1]: r[2] for r in csv.reader(open(os.path.join(HERE, "..", "parts.csv"))) if r[0] == "aux12"}
pin = {(r[1], r[2]): r[4] for r in csv.reader(open(os.path.join(HERE, "..", "connections.csv"))) if r[0] == "aux12"}
num = lambda s: float(re.match(r"[\d.]+", s)[0]) * {"k": 1e3, "u": 1e-6, "n": 1e-9, "R": 1}[re.match(r"[\d.]+(\w)", s)[1]]
# steady load of each branch (W): cad/tools/power_budget.py AUX_12V_W, 40 W Jetson, 9 W an Airy, 2 W the switches, 1.1 W an MCU board, 2 W a hand; 0.6 W the power board
LOAD = {"JET": 40, "AIRY1": 9, "AIRY2": 9, "AIRY3": 9, "SW": 2, "HANDL": 2, "HANDR": 2, "MCUL": 1.1, "MCUR": 1.1, "PDB": 0.6}
ok = lambda name, x, lo, hi, unit: print(f"{'ok ' if lo <= x <= hi else 'BAD'} {name}: {x:.2f} {unit} ({lo:g}..{hi:g})") or lo <= x <= hi
good, total, limit = [], sum(LOAD.values()) / 12, {}
for k in range(10):
    net = pin[f"U{11 + k}", "5"][:-4]
    limit[net] = 2000 / num(val[f"R{11 + k}"]) + 0.04
    amp = LOAD[net] / 12
    good.append(ok(f"{net} limit over its {amp:.2f} A", limit[net] / amp, 1.2, 99, "x"))
    good.append(ok(f"  {net} shorted, brick's current", total - amp + limit[net], 0, 8.33 * 1.1, "A"))      # it limits from 110 %
    slew = 42000 / (num(val[f"C{31 + k}"]) * 1e12)                                                          # V/ms, equation 3
    good.append(ok(f"  {net} largest load capacitance it starts", limit[net] / slew * 1e3, 100, 1e5, "uF"))
div = (num(val["R1"]) + num(val["R2"])) / num(val["R2"])
good += [ok("branches on above", 1.2 * div, 8.5, 10.8, "V"), ok("EN pin at the brick's 16.8 V limit", 16.8 / div, 0, 6, "V"),
         ok("48 V input capacitor", num(val["C1"]) * 1e6, 47, 1e9, "uF"), ok("input current at 36 V, 100 W", 100 / 0.88 / 36, 0, 10, "A (F6)"),
         ok("12 V load", total * 12, 0, 100, "W"), ok("12 V capacitors", sum(num(val[f"C{i}"]) for i in range(5, 9)) * 1e6, 10, 2200, "uF"),
         ok("Jetson electronic fuse heat", (LOAD["JET"] / 12) ** 2 * 0.034 * 1.5, 0, 1, "W")]
near = {f"C{b + k}": f"U{11 + k}.{p}" for k in range(10) for b, p in ((11, 3), (21, 5), (31, 1))}
good.append(not place.check(pcbnew.LoadBoard(os.path.join(HERE, "aux12.kicad_pcb")), near, {}))
raise SystemExit(0 if all(good) else 1)
