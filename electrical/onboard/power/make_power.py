"""Power distribution board (2026-12-07): writes power.kicad_sch, Onboard.kicad_sym, the power rows of
../connections.csv and ../parts.csv, and (run with KiCad's python, which has pcbnew) power.kicad_pcb.

    python3 make_power.py                       # schematic + tables
    /Applications/KiCad/KiCad.app/Contents/Frameworks/Python.framework/Versions/Current/bin/python3 make_power.py
                                                # the same + the board (placement and power planes)
    .../python3 make_power.py route /tmp/dir    # then, in its own run: Freerouting routes the signals (run it
                                                # again if the DRC shows an open connection: it starts from the
                                                # tracks it has)
    python3 make_power.py fab                   # Gerbers, drill, BOM and pick-and-place in fab/

The board of cad/src/real/torso.py POWER_LAYOUT[PDB]: 120 x 85 mm. Pack in from the BMS, Hall sense, MOSFET
motor-bus switch with precharge (closed by the MCU when pack - bus is small), six fuses, brake chopper,
E-stop loop, power-button pass-through. interfaces.md explains it.
"""
import csv
import os
import sys
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "b6dbc5cb-4837-5600-b94e-abc566d43324"
U = lambda *k: str(uuid.uuid5(uuid.UUID(ROOT), "/".join(map(str, k))))

R0603, C0603, C0402, C0805, C1206, C1210 = ("Resistor_SMD:R_0603_1608Metric", "Capacitor_SMD:C_0603_1608Metric",
    "Capacitor_SMD:C_0402_1005Metric", "Capacitor_SMD:C_0805_2012Metric", "Capacitor_SMD:C_1206_3216Metric",
    "Capacitor_SMD:C_1210_3225Metric")
WIRE = "Connector_Wire:SolderWire-0.25sqmm_1x01_D0.65mm_OD1.7mm"
TOLL = "Package_TO_SOT_SMD:Infineon_PG-HSOF-8-1"
SH = "Connector_JST:JST_SH_SM0{0}B-SRSS-TB_1x0{0}-1MP_P1.00mm_Horizontal"
SOT23, SOT235 = "Package_TO_SOT_SMD:SOT-23", "Package_TO_SOT_SMD:SOT-23-5"
FET = "IPT015N10N5ATMA1"          # 100 V, 1.5 mOhm, TOLL

GROUPS = []   # (title, [part]); part = (ref, value, footprint, in_bom, [(num, name, net or None, type)])


def group(title):
    GROUPS.append((title, []))


def part(ref, value, fp, pins, bom=True):
    """pins: [(num, name, net[, type])]; net None = no connect."""
    GROUPS[-1][1].append((ref, value, fp, bom, [p if len(p) == 4 else (*p, "passive") for p in pins]))


def two(ref, value, fp, a, b):
    part(ref, value, fp, [("1", "1", a), ("2", "2", b)])


def single(ref, value, fp, net, bom=False):
    part(ref, value, fp, [("1", "1", net)], bom)


# ---------------------------------------------------------------- the netlist
group("Pack input and Hall current sense")
single("T1", "M6 press-fit stud: pack + from BMS (6 AWG lug)", "MountingHole:MountingHole_6.4mm_M6_Pad_Via", "PACK_P", True)
single("T2", "M6 press-fit stud: pack - from BMS (6 AWG lug)", "MountingHole:MountingHole_6.4mm_M6_Pad_Via", "GND", True)
part("U11", "ACS772ECB-400B-PFF-T", "Sensor_Current:Allegro_CB_PFF",
     [("1", "VCC", "5V", "power_in"), ("2", "GND", "GND", "power_in"), ("3", "VIOUT", "I_HALL", "output"),
      ("4", "IP+", "PACK_P"), ("5", "IP-", "PACK_SENSED")])
two("C17", "100n 16V X7R", C0603, "5V", "GND")
two("R34", "10k 0.1%", R0603, "I_HALL", "I_ADC")
two("R35", "20k 0.1%", R0603, "I_ADC", "GND")
two("C29", "10n C0G", C0603, "I_ADC", "GND")

group("Motor-bus switch")
for i in range(6):
    part(f"Q{5 + i}", FET, TOLL, [("1", "G", f"MAIN_G{i + 1}"), ("2", "S", "MBUS"), ("3", "D", "PACK_SENSED")])
    two(f"R{37 + i}", "4.7R 1%", R0603, "MAIN_G", f"MAIN_G{i + 1}")
part("U10", "LTC7001EMSE#PBF", "Package_SO:MSOP-10-1EP_3x3mm_P0.5mm_EP1.68x1.88mm",
     [("1", "VCC", "ESTOP_OK", "power_in"), ("2", "VCCUV", "MAIN_UV", "input"), ("3", "GND", "GND", "power_in"),
      ("4", "INP", "MAIN_REQ", "input"), ("5", "OVLO", "GND", "input"), ("6", "TGDN", "MAIN_G", "output"),
      ("7", "TGUP", "MAIN_DRV", "output"), ("8", "TS", "MBUS"), ("9", "BST", "MAIN_BST"), ("10", "NC", None),
      ("11", "EP", "GND", "power_in")])
two("R24", "22R 1%", R0603, "MAIN_DRV", "MAIN_G")
two("R25", "10k 1%", R0603, "MAIN_G", "MBUS")
part("D4", "BZT52C15-7-F", "Diode_SMD:D_SOD-123", [("1", "K", "MAIN_G"), ("2", "A", "MBUS")])
two("C30", "2.2u 25V X7R", C0805, "MAIN_BST", "MBUS")      # LTC7001: CB > QG / 1 V, 6 x ~160 nC
two("R49", "130k 1%", R0603, "MAIN_UV", "GND")              # VCC UVLO = 130k x 70 uA = 9.1 V rising
part("D5", "B5100-13-F", "Diode_SMD:D_SMC", [("1", "K", "MBUS"), ("2", "A", "GND")])   # TS clamp (LTC7001 fig. 6)
two("C27", "1u 25V X7R", C0603, "ESTOP_OK", "GND")
two("C28", "100n 25V X7R", C0603, "ESTOP_OK", "GND")
two("R12", "10k 1%", R0603, "MAIN_REQ", "GND")

group("Precharge")
part("Q2", "IRFR9120NTRPBF", "Package_TO_SOT_SMD:TO-252-2",
     [("1", "G", "PRE_GATE"), ("2", "D", "PRE_DRAIN"), ("3", "S", "PACK_SENSED")])
part("D2", "BZT52C12-7-F", "Diode_SMD:D_SOD-123", [("1", "K", "PACK_SENSED"), ("2", "A", "PRE_GATE")])
two("R27", "47k 1%", R0603, "PRE_GATE", "PACK_SENSED")
two("R28", "4.7k 1%", "Resistor_SMD:R_1206_3216Metric", "PRE_GATE", "PRE_PULL")
part("Q3", "MMBTA42LT1G", SOT23, [("1", "B", "PRE_BASE"), ("2", "E", "PRE_EMIT"), ("3", "C", "PRE_PULL")])
two("R29", "4.7k 1%", R0603, "PRE_REQ", "PRE_BASE")
two("R30", "47k 1%", R0603, "PRE_BASE", "GND")
part("Q4", "MMBT3904LT1G", SOT23, [("1", "B", "PERMIT_BASE"), ("2", "E", "GND"), ("3", "C", "PRE_EMIT")])
two("R31", "10k 1%", R0603, "ESTOP_OK", "PERMIT_BASE")
two("R32", "47k 1%", R0603, "PERMIT_BASE", "GND")
two("R13", "10k 1%", R0603, "PRE_REQ", "GND")
part("D1", "STTH2R06A", "Diode_SMD:D_SMA", [("1", "K", "PRE_DIODE_OUT"), ("2", "A", "PRE_DRAIN")])
part("R43", "47R 35W D2TO035C47R00FTE3", "Package_TO_SOT_SMD:TO-263-2",
     [("1", "1", "PRE_DIODE_OUT"), ("2", "TAB", None), ("3", "3", "MBUS")])

group("Fuses and outputs")
for ref, amps, pn, out in (("F1", 125, "142.5631.6122", "ARM_L_OUT"), ("F2", 125, "142.5631.6122", "ARM_R_OUT"),
                           ("F3", 60, "142.5631.5602", "LEG_L_OUT"), ("F4", 60, "142.5631.5602", "LEG_R_OUT")):
    two(ref, f"{amps}A 58V BF1 {pn}", "Onboard:Fuse_Littelfuse_BF1_M5", "MBUS", out)
    # the limb cable's ring lug, stacked on the fuse's output stud (a part, not a footprint)
    single(f"P{ref[1]}", f"Ring lug M5 {8 if amps > 100 else 10} AWG: {out[:-4].replace('_', ' ').lower()} +", "", out, True)
two("F5", "20A 72V 0456020.ER", "Onboard:Fuse_Littelfuse_456_20-30A", "MBUS", "WAIST_OUT")
two("F6", "10A 0451010.MRL", "Fuse:Fuse_Littelfuse-NANO2-451_453", "PACK_SENSED", "ELEC_OUT")
single("T3", "M5 press-fit stud: arms - (2 x 8 AWG lugs)", "MountingHole:MountingHole_5.3mm_M5_Pad_Via", "GND", True)
single("T4", "M5 press-fit stud: legs - (2 x 10 AWG lugs)", "MountingHole:MountingHole_5.3mm_M5_Pad_Via", "GND", True)
two("J8", "XT60PW-M waist", "Connector_AMASS:AMASS_XT60PW-M_1x02_P7.20mm_Horizontal", "WAIST_OUT", "GND")
two("J7", "XT30PW-M DC-DC in", "Connector_AMASS:AMASS_XT30PW-M_1x02_P2.50mm_Horizontal", "ELEC_OUT", "GND")

group("Logic supply")
single("W1", "Soldered lead 0.25 mm2", WIRE, "AUX12_KEEP")
single("W2", "Soldered lead 0.25 mm2", WIRE, "GND")
part("U1", "LMR36015ARNXR", "Package_DFN_QFN:Texas_RNX0012C_VQFN-14-11-1EP_2x3mm_P0.5mm_EP0.25x1.825mm",
     [("1", "PGND", "GND"), ("2", "VIN", "AUX12_KEEP"), ("3", "NC_SW", "SW"), ("4", "BOOT", "BOOT"),
      ("5", "VCC", "BUCK_VCC"), ("6", "AGND", "GND"), ("7", "FB", "FB"), ("8", "PG", None), ("9", "EN", "AUX12_KEEP"),
      ("10", "VIN", "AUX12_KEEP"), ("11", "PGND", "GND"), ("12", "SW", "SW")])
two("C1", "4.7u 100V X7R", C1210, "AUX12_KEEP", "GND")
two("C2", "220n 100V X7R", C0805, "AUX12_KEEP", "GND")
two("C3", "220n 100V X7R", C0805, "AUX12_KEEP", "GND")
two("C4", "100n 16V X7R", C0603, "BOOT", "SW")
two("C5", "1u 10V X7R", C0603, "BUCK_VCC", "GND")
two("L1", "XAL5030-153MEC", "Inductor_SMD:L_Coilcraft_XAL5030-XXX", "SW", "5V")
for r in ("C6", "C7", "C8"):
    two(r, "22u 16V X5R", C1206, "5V", "GND")
two("R1", "100k 1%", R0603, "5V", "FB")
two("R2", "24.9k 1%", R0603, "FB", "GND")
two("C9", "20p C0G", C0603, "5V", "FB")
part("U2", "TLV75533PDBVR", SOT235, [("1", "IN", "5V", "power_in"), ("2", "GND", "GND", "power_in"),
                                     ("3", "EN", "5V", "input"), ("4", "NC", None), ("5", "OUT", "3V3", "power_out")])
two("C10", "1u 10V X7R", C0603, "5V", "GND")
two("C11", "2.2u 10V X7R", C0603, "3V3", "GND")

group("MCU")
MCU = {"7": "PACK_ADC", "8": "BUS_ADC", "9": "I_ADC", "10": "TEMP_ADC", "11": "START_REQ", "12": "MAIN_REQ",
       "13": "PRE_REQ", "14": "HARD_STOP_STATUS", "19": "UART_TX", "21": "UART_RX", "24": "SWDIO", "25": "SWCLK",
       "2": "HSE", "6": "NRST"}
NAMES = ("PB9 PC14 PC15 VDD VSS PF2 PA0 PA1 PA2 PA3 PA4 PA5 PA6 PA7 PB0 PB1 PB2 PA8 PA9 PC6 PA10 PA11 PA12 PA13 "
         "PA14 PA15 PB3 PB4 PB5 PB6 PB7 PB8 VSS_EP").split()
part("U3", "STM32G0B1KBU6", "Package_DFN_QFN:QFN-32-1EP_5x5mm_P0.5mm_EP3.45x3.45mm",
     [(str(i), n, {"VDD": "3V3", "VSS": "GND", "VSS_EP": "GND"}.get(n, MCU.get(str(i))),
       "power_in" if n.startswith("V") else "bidirectional") for i, n in enumerate(NAMES, 1)])
two("C12", "100n 16V X7R", C0402, "3V3", "GND")
two("C13", "100n 16V X7R", C0402, "3V3", "GND")
two("C14", "4.7u 10V X7R", C0805, "3V3", "GND")
two("C15", "100n 16V X7R", C0603, "NRST", "GND")
two("R3", "10k 1%", R0603, "NRST", "3V3")
for i, n in enumerate(("3V3", "GND", "SWDIO", "SWCLK", "NRST"), 1):
    single(f"TP{i}", f"Probe {n}", "TestPoint:TestPoint_Pad_D1.0mm", n)
part("Y1", "ASE-8.000MHZ-LC-T", "Oscillator:Oscillator_SMD_Abracon_ASE-4Pin_3.2x2.5mm",
     [("1", "1", "3V3"), ("2", "2", "GND"), ("3", "3", "HSE"), ("4", "4", "3V3")])
two("C16", "100n 16V X7R", C0603, "3V3", "GND")

group("Pack and bus voltage")
two("R4", "100k 0.1%", R0603, "PACK_SENSED", "PACK_SENSE_MID")
two("R5", "100k 0.1%", R0603, "PACK_SENSE_MID", "PACK_ADC")
two("R6", "10k 0.1%", R0603, "PACK_ADC", "GND")
two("C18", "10n C0G", C0603, "PACK_ADC", "GND")
two("R7", "100k 0.1%", R0603, "MBUS", "BUS_SENSE_MID")
two("R8", "100k 0.1%", R0603, "BUS_SENSE_MID", "BUS_ADC")
two("R9", "10k 0.1%", R0603, "BUS_ADC", "GND")
two("C19", "10n C0G", C0603, "BUS_ADC", "GND")

group("Brake chopper (51.0 V on, 50.6 V off)")
part("U5", "TPS7A4001DGNR", "Package_SO:MSOP-8-1EP_3x3mm_P0.65mm_EP1.68x1.88mm",
     [("1", "OUT", "BRAKE_11V", "power_out"), ("2", "FB", "BRAKE_FB", "input"), ("3", "NC", None),
      ("4", "GND", "GND", "power_in"), ("5", "EN", "MBUS", "input"), ("6", "NC", None), ("7", "NC", None),
      ("8", "IN", "MBUS", "power_in"), ("9", "EP", "GND", "power_in")])
two("C20", "2.2u 100V X7R", C1210, "MBUS", "GND")
two("C21", "22u 25V X7R", C1210, "BRAKE_11V", "GND")
two("R15", "84.5k 1%", R0603, "BRAKE_11V", "BRAKE_FB")
two("R16", "10k 1%", R0603, "BRAKE_FB", "GND")
part("U6", "TLV76050DBZR", SOT23, [("1", "OUT", "BRAKE_5V", "power_out"), ("2", "IN", "BRAKE_11V", "power_in"),
                                   ("3", "GND", "GND", "power_in")])
two("C22", "1u 16V X7R", C0603, "BRAKE_11V", "GND")
two("C23", "1u 16V X7R", C0603, "BRAKE_5V", "GND")
part("U7", "LM4040A25IDBZR", SOT23, [("1", "K", "BRAKE_REF"), ("2", "A", "GND"), ("3", "NC", "GND")])
two("R17", "4.7k 1%", R0603, "BRAKE_5V", "BRAKE_REF")
part("U8", "TLV3201AIDBVR", SOT235, [("1", "OUT", "BRAKE_ON", "output"), ("2", "VEE", "GND", "power_in"),
                                     ("3", "IN+", "BRAKE_DIV", "input"), ("4", "IN-", "BRAKE_REF", "input"),
                                     ("5", "VCC", "BRAKE_5V", "power_in")])
two("C24", "100n 16V X7R", C0603, "BRAKE_5V", "GND")
# 2 x 42.7k over 4.42k, 1.07M hysteresis from the push-pull output: 51.00 V on, 50.60 V off (2.5 V ref, 5.0 V out)
two("R18", "42.7k 0.1%", R0603, "MBUS", "BRAKE_MID")
two("R19", "42.7k 0.1%", R0603, "BRAKE_MID", "BRAKE_DIV")
two("R20", "4.42k 0.1%", R0603, "BRAKE_DIV", "GND")
two("R21", "1.07M 0.1%", R0603, "BRAKE_ON", "BRAKE_DIV")
part("U9", "UCC27517DBVR", SOT235, [("1", "VDD", "BRAKE_11V", "power_in"), ("2", "GND", "GND", "power_in"),
                                    ("3", "IN+", "BRAKE_ON", "input"), ("4", "IN-", "GND", "input"),
                                    ("5", "OUT", "BRAKE_DRV", "output")])
two("C25", "1u 16V X7R", C0603, "BRAKE_11V", "GND")
two("C26", "100n 16V X7R", C0603, "BRAKE_11V", "GND")
two("R22", "10R 1%", R0603, "BRAKE_DRV", "BRAKE_GATE")
two("R23", "10k 1%", R0603, "BRAKE_GATE", "GND")
part("Q11", FET, TOLL, [("1", "G", "BRAKE_GATE"), ("2", "S", "GND"), ("3", "D", "BRAKE_LOW")])
part("D3", "B5100-13-F", "Diode_SMD:D_SMC", [("1", "K", "MBUS"), ("2", "A", "BRAKE_LOW")])
two("J9", "XT30PW-M brake resistor 2.2R", "Connector_AMASS:AMASS_XT30PW-M_1x02_P2.50mm_Horizontal", "MBUS", "BRAKE_LOW")
two("C31", "4.7u 100V X7R", C1210, "MBUS", "GND")
two("C32", "4.7u 100V X7R", C1210, "MBUS", "GND")
two("J3", "SM02B-SRSS-TB", SH.format(2), "TEMP_ADC", "GND")
two("R10", "10k 1%", R0603, "3V3", "TEMP_ADC")

group("E-stop, drive enable, power button")
two("J5", "SM02B-SRSS-TB E-stop NC", SH.format(2), "AUX12_KEEP", "ESTOP_OK")
two("R44", "10k 1%", R0603, "ESTOP_OK", "GND")
two("R26", "30.1k 1%", R0603, "ESTOP_OK", "HARD_STOP_STATUS")
two("R14", "10k 1%", R0603, "HARD_STOP_STATUS", "GND")
two("R45", "30.1k 1%", R0603, "ESTOP_OK", "DRIVE_EN_R")
two("R46", "10k 1%", R0603, "DRIVE_EN_R", "GND")
two("R47", "30.1k 1%", R0603, "ESTOP_OK", "DRIVE_EN_L")
two("R48", "10k 1%", R0603, "DRIVE_EN_L", "GND")
part("J4", "SM04B-SRSS-TB power button", SH.format(4),
     [("1", "1", "BMS_WAKE_A"), ("2", "2", "BMS_WAKE_B"), ("3", "3", "START_REQ"), ("4", "4", "GND")])
two("R11", "10k 1%", R0603, "3V3", "START_REQ")
two("J6", "SM02B-SRSS-TB BMS wake", SH.format(2), "BMS_WAKE_A", "BMS_WAKE_B")

group("Mounting")
for i in range(1, 5):
    part(f"H{i}", "M3 standoff", "MountingHole:MountingHole_3.2mm_M3", [], bom=False)

group("Links to MCU R and MCU L")
part("J1", "SM05B-SRSS-TB MCU R", SH.format(5), [("1", "1", "UART_TX"), ("2", "2", "UART_RX"), ("3", "3", "I_ADC"),
                                                ("4", "4", "DRIVE_EN_R"), ("5", "5", "GND")])
two("J2", "SM02B-SRSS-TB MCU L", SH.format(2), "DRIVE_EN_L", "GND")

FLAGS = ("GND", "5V", "AUX12_KEEP", "MBUS", "ESTOP_OK")
PARTS = [p for _, ps in GROUPS for p in ps]


# ---------------------------------------------------------------- schematic
def sym(ref, value, fp, bom, pins, lib=False):
    n = len(pins)
    left = (n + 1) // 2 if n > 1 else 1
    h = max(left, n - left) * 2.54 / 2 + 1.27
    name = f"{ref}_power" if lib else f"Onboard:{ref}_power"
    out = [f'(symbol "{name}"(in_bom {"yes" if bom else "no"})(on_board yes)'
           f'(property "Reference" "{ref.rstrip("0123456789")}" (at 0 {h + 2.73:.2f} 0)(effects(font(size 1 1))))'
           f'(property "Value" "{value}" (at 0 {h + 0.73:.2f} 0)(effects(font(size 1 1))))'
           f'(property "Footprint" "{fp}" (at 0 0 0)(effects(font(size 1 1))(hide yes)))'
           f'(symbol "{ref}_power_0_1"(rectangle(start -13.97 {h:.2f})(end 13.97 {-h:.2f})'
           f'(stroke(width 0.254)(type default))(fill(type background))))(symbol "{ref}_power_1_1"']
    for k, (num, pname, _, typ) in enumerate(pins):
        x, y, a = pin_at(k, left)
        out.append(f'(pin {typ} line(at {x} {y:.2f} {a})(length 5.08)(name "{pname}"(effects(font(size 0.9 0.9))))'
                   f'(number "{num}"(effects(font(size 0.9 0.9)))))')
    return "".join(out).replace("(on_board yes)", "(on_board no)" if not fp else "(on_board yes)") + "))"


def pin_at(k, left):
    if k < left:
        return -19.05, (left - 1) * 1.27 - 2.54 * k, 0
    n_right = k - left
    return 19.05, (left - 1) * 1.27 - 2.54 * n_right, 180


def write_sch():
    proj = f'(project "power"(path "/{ROOT}"'
    body, x, y, col = [], 76.2, 30.48, 0
    for title, parts in GROUPS:
        if y > 760:
            col, y = col + 1, 30.48
        x = 76.2 + 147.32 * col
        body.append(f'(text "{title}"(at {x - 37:.2f} {y:.2f} 0)(effects(font(size 1.8 1.8))(justify left))(uuid {U("t", title)}))')
        y += 10.16
        for ref, value, fp, bom, pins in parts:
            left = (len(pins) + 1) // 2 if len(pins) > 1 else 1
            half = max(left, len(pins) - left) * 1.27 + 1.27
            if y + 2 * half > 800:
                col, y = col + 1, 30.48
                x = 76.2 + 147.32 * col
            cy = y + half
            body.append(f'(symbol(lib_id "Onboard:{ref}_power")(at {x:.2f} {cy:.2f} 0)(unit 1)(in_bom {"yes" if bom else "no"})'
                        f'(on_board {"yes" if fp else "no"})(uuid {U("s", ref)})(property "Reference" "{ref}" (at {x - 14:.2f} {cy - half - 2:.2f} 0)'
                        f'(effects(font(size 1 1))))(property "Value" "{value}" (at {x + 7:.2f} {cy - half - 2:.2f} 0)'
                        f'(effects(font(size 1 1))))(property "Footprint" "{fp}" (at {x:.2f} {cy - half - 3:.2f} 0)'
                        f'(effects(font(size 1 1))(hide yes)))(instances{proj}(reference "{ref}")(unit 1)))))')
            for k, (num, _, net, _) in enumerate(pins):
                px, py, a = pin_at(k, left)
                ex, ey = x + px, cy - py
                if net is None:
                    body.append(f'(no_connect(at {ex:.2f} {ey:.2f})(uuid {U("nc", ref, num)}))')
                    continue
                lx = ex - 5.08 if a == 0 else ex + 5.08
                body.append(f'(wire(pts(xy {ex:.2f} {ey:.2f})(xy {lx:.2f} {ey:.2f}))(stroke(width 0)(type default))'
                            f'(uuid {U("w", ref, num)}))(label "{net}"(at {lx:.2f} {ey:.2f} {180 if a == 0 else 0})'
                            f'(effects(font(size 0.95 0.95))(justify left bottom))(uuid {U("l", ref, num)}))')
            y = cy + half + 5.08
    for i, net in enumerate(FLAGS, 1):
        fx, fy = 50.8 + 50.8 * i, 825.5
        body.append(f'(symbol(lib_id "power:PWR_FLAG")(at {fx:.2f} {fy:.2f} 0)(unit 1)(in_bom no)(on_board no)(uuid {U("f", net)})'
                    f'(property "Reference" "#FLG0{i}" (at {fx:.2f} {fy:.2f} 0)(effects(font(size 1 1))(hide yes)))'
                    f'(property "Value" "PWR_FLAG" (at {fx:.2f} {fy - 3:.2f} 0)(effects(font(size 1 1))))'
                    f'(instances{proj}(reference "#FLG0{i}")(unit 1)))))(label "{net}"(at {fx:.2f} {fy:.2f} 0)'
                    f'(effects(font(size 1 1))(justify left bottom))(uuid {U("fl", net)}))')
    old = open(os.path.join(HERE, "power.kicad_sch")).read()
    flag = old[old.index('\t(symbol "power:PWR_FLAG"'):old.index('(symbol "Onboard:')]  # KiCad's own PWR_FLAG
    head = (f'(kicad_sch(version 20250114)(generator eeschema)(uuid {ROOT})(paper "A0")'
            f'(title_block(title "POWER distribution board")(rev "P2")(date "2026-12-07"))(lib_symbols\n')
    libs = "".join(sym(*p) for p in PARTS)
    open(os.path.join(HERE, "power.kicad_sch"), "w").write(head + flag + libs + ")" + "".join(body) + "(embedded_fonts no))")
    open(os.path.join(HERE, "Onboard.kicad_sym"), "w").write(
        "(kicad_symbol_lib(version 20241209)(generator kicad_symbol_editor)" + "".join(sym(*p, lib=True) for p in PARTS) + ")")


def write_tables():
    for name, rows in (("connections.csv", [[r, n, pn, net] for r, _, _, _, ps in PARTS for n, pn, net, _ in ps if net]),
                       ("parts.csv", [[r, v, fp, t] for t, ps in GROUPS for r, v, fp, _, _ in ps])):
        path = os.path.join(HERE, "..", name)
        old = list(csv.reader(open(path)))
        keep = [r for r in old if r[0] != "power"]
        at = next(i for i, r in enumerate(old) if r[0] == "power")      # keep the power block where it was
        at = sum(1 for r in old[:at] if r[0] != "power")
        new = keep[:at] + [["power", *r] for r in rows] + keep[at:]
        csv.writer(open(path, "w", newline=""), lineterminator="\r\n").writerows(new)


# ---------------------------------------------------------------- board
W, H = 120.0, 85.0
# x, y (mm, board top-left origin, y down), rotation (deg), side. Power parts placed by hand; the rest packed.
PLACE = {
    "T1": (9, 13, 0), "T2": (9, 75, 0), "T3": (22, 77, 0), "T4": (34, 77, 0),
    "U11": (30, 2.5, 180),                                   # IP+ (pack) left, IP- right
    **{f"Q{5 + i}": (45 + 12 * i, 11, 90) for i in range(6)},   # drain tab up
    "F1": (55, 61, 270), "F2": (71.5, 61, 270), "F3": (88, 61, 270), "F4": (104.5, 61, 270),
    "F5": (44, 34, 180), "J8": (17.5, 58, 90),
    "F6": (35, 31, 270), "J7": (14.5, 34, 90), "W1": (30, 41.5, 0), "W2": (33.5, 41.5, 0),   # 12 V from the DC-DC
    "R43": (62, 26, 0), "D1": (73, 22, 0), "Q2": (76, 31, 0), "C31": (84, 21, 0), "C32": (84, 26, 0),
    "Q11": (96, 27, 0), "D3": (88, 36, 0), "J9": (106, 28, 270),
    "H1": (3.5, 3.5, 0), "H2": (116.5, 3.5, 0), "H3": (116.5, 81.5, 0), "H4": (44.5, 81.5, 0),
    **{f"R{37 + i}": (40.8 + 12 * i, 19.5, 90, "B") for i in range(6)},   # under each gate pad
}
STACK = ("J1", "J2", "J4", "J6", "J5", "J3")   # JST SH, mouth to the right edge, stacked down from J9
REGION = {  # group -> side, x0, y0, x1, y1: its small parts are packed there, next to the parts they serve
    "Pack input and Hall current sense": ("B", 17, 1, 43, 12),
    "Motor-bus switch": ("B", 44, 22, 62, 38),
    "Precharge": ("B", 62, 22, 74, 38),
    "Logic supply": ("F", 21, 38.5, 43, 55),
    "MCU": ("F", 21, 55, 47, 72),
    "Pack and bus voltage": ("F", 21, 55, 47, 72),
    "Brake chopper (51.0 V on, 50.6 V off)": [("B", 74, 20, 89.4, 39.6), ("B", 103.5, 31, 112, 39.6)],   # beside Q11
    "E-stop, drive enable, power button": ("B", 50, 50, 110, 72),
}
ELEC = [(12.5, 31.6), (37.0, 31.6), (37.0, 36.6), (12.5, 36.6)]
WAIST_F = [(37.4, 30.9), (43.4, 30.9), (43.4, 38.2), (37.4, 38.2)]
WAIST_B = [(37.4, 30.9), (43.5, 30.9), (43.5, 52), (27, 52), (27, 62), (14.6, 62), (14.6, 54.5), (21, 54.5), (21, 46),
           (37.4, 46)]
BRAKE = [(93.0, 20.5), (109.5, 20.5), (109.5, 25.4), (103.3, 25.4), (103.3, 33.0), (94.5, 33.0), (94.5, 38.6),
         (89.6, 38.6), (89.6, 32.6), (93.0, 32.6)]
ZONES = [  # net, layers, priority, polygon (the GND fill takes what is left on every layer)
    ("PACK_P", ("F.Cu", "In2.Cu"), 3, [(0.5, 0.5), (28, 0.5), (28, 30), (0.5, 30)]),
    ("PACK_SENSED", ("F.Cu", "In2.Cu"), 2, [(28.6, 0.5), (119.5, 0.5), (119.5, 9.5), (40, 9.5), (40, 30.5),
                                             (28.6, 30.5)]),
    ("MBUS", ("F.Cu", "In2.Cu"), 2, [(40.6, 12.5), (119.5, 12.5), (119.5, 50), (44, 50), (44, 30.5), (40.6, 30.5)]),
    # 10 A to the DC-DC (J7), 20 A to the waist (J8: F5's pad, then down the back and In2), 23 A brake (Q11, J9, D3)
    ("ELEC_OUT", ("F.Cu",), 3, ELEC),
    ("WAIST_OUT", ("F.Cu",), 3, WAIST_F),
    ("WAIST_OUT", ("B.Cu", "In2.Cu"), 3, WAIST_B),
    ("BRAKE_LOW", ("F.Cu",), 3, BRAKE),
    ("GND", ("F.Cu", "In1.Cu", "B.Cu", "In2.Cu"), 0, [(0.5, 0.5), (119.5, 0.5), (119.5, 84.5), (0.5, 84.5)]),
]
# no signal tracks where the big currents run (vias may pass)
KEEPOUT = [("F.Cu", ELEC), ("F.Cu", WAIST_F), ("B.Cu", WAIST_B), ("F.Cu", BRAKE),
           ("F.Cu", [(0.5, 0.5), (28, 0.5), (28, 30), (0.5, 30)]),                       # pack + to the Hall sensor
           ("F.Cu", [(28.6, 0.5), (119.5, 0.5), (119.5, 9.5), (28.6, 9.5)]),             # sensed pack to the drains
           ("F.Cu", [(28.6, 9.5), (40, 9.5), (40, 30.5), (28.6, 30.5)]),                 # Hall out to the drains
           ("F.Cu", [(44, 38), (112, 38), (112, 50), (44, 50)])] + [                     # bus to the fuses
           ("F.Cu", [(x0, 17.8), (x1, 17.8), (x1, 20.4), (x0, 20.4)])                    # below the sources, between
           for x0, x1 in [(41.8 + 12 * i, 52.0 + 12 * i) for i in range(5)] + [(101.8, 112)]]   # the gate pins
# (net, x, y[, diameter, drill]): F5's waist pad down to B and In2, Q11's source pad down to the GND planes
# (0.8/0.4 mm); in every MOSFET's source and drain pad, 0.6/0.3 mm vias to the In2 bus and sensed-pack planes
VIAS = ([("WAIST_OUT", x, 31.8 + 1.2 * k) for x in (38.5, 40.3) for k in range(5)] +
        [("WAIST_OUT", 42.4, 31.6 + 1.2 * k) for k in range(6)] +
        [("GND", x, 24.3 + 1.2 * k) for x in (90.1, 91.4) for k in range(6)] +
        [("MBUS", 42.4 + 12 * i + 1.3 * k, y, 0.6, 0.3) for i in range(6) for k in range(6) for y in (15.6, 16.9)] +
        [("PACK_SENSED", 41.2 + 12 * i + 1.5 * k, y, 0.6, 0.3) for i in range(6) for k in range(6)
         for y in (5.2, 6.7, 8.2)])


def outline(z, poly):
    import pcbnew
    ol = z.Outline()
    ol.NewOutline()
    for x, y in poly:
        ol.Append(pcbnew.FromMM(x), pcbnew.FromMM(y))


def add_vias(b, vias):
    import pcbnew
    for name, x, y, *size in vias:
        dia, drill = size or (0.8, 0.4)
        v = pcbnew.PCB_VIA(b)
        v.SetPosition(pcbnew.VECTOR2I(pcbnew.FromMM(x), pcbnew.FromMM(y)))
        v.SetWidth(pcbnew.FromMM(dia))
        v.SetDrill(pcbnew.FromMM(drill))
        v.SetNet(b.FindNet("/" + name))
        b.Add(v)


def write_pcb():
    import pcbnew
    fpdir = "/Applications/KiCad/KiCad.app/Contents/SharedSupport/footprints"
    io = pcbnew.PCB_IO_MGR.FindPlugin(pcbnew.PCB_IO_MGR.KICAD_SEXP)   # pcbnew.FootprintLoad is broken in 10.0
    items = [p for p in PARTS if p[2]]
    lib = lambda fp: os.path.join(HERE, "Onboard.pretty") if fp.startswith("Onboard:") else \
        os.path.join(fpdir, fp.split(":")[0] + ".pretty")
    loaded = [io.FootprintLoad(lib(fp), fp.split(":")[1]) for _, _, fp, _, _ in items]   # before any b.Remove: it
    path = os.path.join(HERE, "power.kicad_pcb")                                       # breaks later loads
    b = pcbnew.LoadBoard(path)                      # keeps the stackup, rules and net classes
    gone = list(b.GetFootprints()) + list(b.GetTracks()) + list(b.Zones()) + list(b.GetDrawings())
    for it in gone:
        b.Remove(it)
    mm = pcbnew.FromMM
    nets = {}

    def net(name):
        if name not in nets:
            nets[name] = pcbnew.NETINFO_ITEM(b, name if name.startswith("unconnected-") else "/" + name)
            b.Add(nets[name])
        return nets[name]

    for (x0, y0), (x1, y1) in (((0, 0), (W, 0)), ((W, 0), (W, H)), ((W, H), (0, H)), ((0, H), (0, 0))):
        s = pcbnew.PCB_SHAPE(b)
        s.SetShape(pcbnew.SHAPE_T_SEGMENT)
        s.SetStart(pcbnew.VECTOR2I(mm(x0), mm(y0)))
        s.SetEnd(pcbnew.VECTOR2I(mm(x1), mm(y1)))
        s.SetLayer(pcbnew.Edge_Cuts)
        s.SetWidth(mm(0.1))
        b.Add(s)
    for (ref, value, fp, bom, pins), f in zip(items, loaded):
        f.SetFPIDAsString(fp)
        f.SetReference(ref)
        f.SetValue(value)
        pn = {p[0]: p[2] or f"unconnected-({ref}-{p[1]}-Pad{p[0]})" for p in pins}   # as eeschema names them
        for pad in f.Pads():
            if pn.get(pad.GetNumber()):
                pad.SetNet(net(pn[pad.GetNumber()]))
        f.SetExcludedFromBOM(not bom)
        b.Add(f)
        if ref in PLACE:
            x, y, a, *side = PLACE[ref]
            f.SetPosition(pcbnew.VECTOR2I(mm(x), mm(y)))
            f.SetOrientationDegrees(a)
            if side:
                f.Flip(f.GetPosition(), pcbnew.FLIP_DIRECTION_LEFT_RIGHT)
    add_vias(b, VIAS)
    y = 33.5
    for ref in STACK:                                # mouth (local +y) turned to +x, flush with the right edge
        f = b.FindFootprintByReference(ref)
        f.SetOrientationDegrees(90)
        bb = f.GetCourtyard(pcbnew.F_CrtYd).BBox()
        f.Move(pcbnew.VECTOR2I(mm(W - 0.2) - bb.GetRight(), mm(y) - bb.GetTop()))
        y += pcbnew.ToMM(bb.GetHeight()) + 0.4
        PLACE[ref] = None
    for title, ps in GROUPS:
        fps = [b.FindFootprintByReference(r) for r, _, fp, _, _ in ps if fp and r not in PLACE]
        if fps:
            pack(b, fps, REGION[title], pcbnew)
    for f in b.GetFootprints():                      # designators on the assembly (Fab) layers: the silk stays clear
        for t in (f.Reference(), f.Value()):
            t.SetLayer(pcbnew.B_Fab if f.IsFlipped() else pcbnew.F_Fab)
    for name, layers, prio, poly in ZONES:
        for layer in layers:
            z = pcbnew.ZONE(b)
            z.SetLayer(b.GetLayerID(layer))
            z.SetNet(net(name))
            z.SetAssignedPriority(prio)
            z.SetMinThickness(mm(0.25))
            z.SetLocalClearance(mm(0.4))
            z.SetPadConnection(pcbnew.ZONE_CONNECTION_FULL)
            z.SetIslandRemovalMode(pcbnew.ISLAND_REMOVAL_MODE_ALWAYS)
            outline(z, poly)
            b.Add(z)
    for layer, poly in KEEPOUT:
        z = pcbnew.ZONE(b)
        z.SetLayer(b.GetLayerID(layer))
        z.SetIsRuleArea(True)
        z.SetDoNotAllowTracks(True)
        z.SetDoNotAllowVias(False)
        z.SetDoNotAllowPads(False)
        z.SetDoNotAllowFootprints(False)
        z.SetDoNotAllowZoneFills(False)
        outline(z, poly)
        b.Add(z)
    b.RemoveUnusedNets(None)
    fill(b)
    b.Save(path)


def pack(b, fps, areas, pcbnew):
    """Shelf-pack a group's small parts into its area(s), tallest first."""
    mm, gap = pcbnew.FromMM, 0.6
    areas = list(areas) if isinstance(areas, list) else [areas]
    fps.sort(key=lambda f: -f.GetBoundingBox(False).GetHeight())
    side, x0, y0, x1, y1 = areas.pop(0)
    x, y, row = x0, y0, 0
    for f in fps:
        while True:
            if side == "B" and not f.IsFlipped():
                f.Flip(f.GetPosition(), pcbnew.FLIP_DIRECTION_LEFT_RIGHT)
            bb = f.GetBoundingBox(False)
            w, h = pcbnew.ToMM(bb.GetWidth()) + gap, pcbnew.ToMM(bb.GetHeight()) + gap
            if x + w > x1:
                x, y, row = x0, y + max(row, 0.5), 0
            if y + h <= y1 and not hits(b, f, x, y, w, h, side, pcbnew):
                break
            if y + h > y1:
                if not areas:
                    raise SystemExit(f"{f.GetReference()} does not fit")
                side, x0, y0, x1, y1 = areas.pop(0)
                x, y, row = x0, y0, 0
                continue
            x += 1.0
        ox, oy = pcbnew.ToMM(bb.GetX() - f.GetPosition().x), pcbnew.ToMM(bb.GetY() - f.GetPosition().y)
        f.SetPosition(pcbnew.VECTOR2I(mm(x - ox + gap / 2), mm(y - oy + gap / 2)))
        x, row = x + w, max(row, h)
        PLACE[f.GetReference()] = None


def hits(b, f, x, y, w, h, side, pcbnew):
    """Does (x, y, w, h) overlap a placed part: its courtyard on the same side, the pads of a through-hole part
    on the other side?"""
    def over(bb, m=0.0):
        gx, gy, gw, gh = (pcbnew.ToMM(v) for v in (bb.GetX(), bb.GetY(), bb.GetWidth(), bb.GetHeight()))
        return x < gx + gw + m and gx - m < x + w and y < gy + gh + m and gy - m < y + h
    if any(over(v.GetBoundingBox(), 0.3) for v in b.GetTracks()):
        return True
    for g in b.GetFootprints():
        if g is f or g.GetReference() not in PLACE:
            continue
        if (side == "B") == g.IsFlipped():
            if over(g.GetBoundingBox(False)):
                return True
        elif any(over(p.GetBoundingBox(), 0.8) for p in g.Pads()
                 if p.GetAttribute() in (pcbnew.PAD_ATTRIB_PTH, pcbnew.PAD_ATTRIB_NPTH)):
            return True
    return False


POURED = ("PACK_P", "ELEC_OUT", "WAIST_OUT", "BRAKE_LOW")   # joined by their pours only: the router leaves them
FR = "/private/tmp/onboard-eng/freerouting-cli"            # Freerouting 2.6 CLI


def route(tmp):
    """Route the signals with Freerouting: In1 (GND) and In2 (bus, sensed pack) are planes, F and B carry tracks.
    A separate run from write_pcb: pcbnew cannot load a second board in a process that removed items."""
    import pcbnew
    import re
    import subprocess
    path = os.path.join(HERE, "power.kicad_pcb")
    b = pcbnew.LoadBoard(path)
    for layer in (pcbnew.In1_Cu, pcbnew.In2_Cu):
        b.SetLayerType(layer, pcbnew.LT_POWER)
    dsn, ses = os.path.join(tmp, "power.dsn"), os.path.join(tmp, "power.ses")
    pcbnew.ExportSpecctraDSN(b, dsn)
    text, out, k = open(dsn).read(), [], 0
    planes = ("(plane /GND (polygon In1.Cu", "(plane /MBUS (polygon In2.Cu", "(plane /PACK_SENSED (polygon In2.Cu")
    while (i := text.find("(plane ", k)) >= 0:  # the router sees only the inner planes (outer pours come after)
        depth, j = 0, i
        while True:
            depth += {"(": 1, ")": -1}.get(text[j], 0)
            j += 1
            if depth == 0:
                break
        out.append(text[k:j] if text.startswith(planes, i) else text[k:i])
        k = j
    text = "".join(out) + text[k:]
    for _, x, y, *_ in VIAS:            # the stitching vias stay put; tracks from an earlier run may move
        text = re.sub(r"(\(via \S+\s+%d %d \(net [^)]*\))\(type route\)" % (round(x * 1000), round(-y * 1000)),
                      r"\1(type protect)", text)
    for n in POURED:                    # drop the poured nets from the network: their pads are obstacles
        text = re.sub(r"\n\s*\(via [^\n]*\(net /%s\)[^\n]*" % n, "", text)
        text = re.sub(r"\(net /%s\b[^()]*\(pins[^()]*\)\s*\)" % n, "", text)
        text = re.sub(r"\s/%s(?=[\s)])" % n, "", text)
    open(dsn, "w").write(text)
    subprocess.run([FR, "-de", dsn, "-do", ses, "-mp", "40", "-mt", "1"], check=True)
    for layer in (pcbnew.In1_Cu, pcbnew.In2_Cu):
        b.SetLayerType(layer, pcbnew.LT_SIGNAL)
    if not pcbnew.ImportSpecctraSES(b, ses):
        raise SystemExit("SES import failed")
    have = {(round(pcbnew.ToMM(v.GetPosition().x), 2), round(pcbnew.ToMM(v.GetPosition().y), 2))
            for v in b.GetTracks() if v.Type() == pcbnew.PCB_VIA_T}
    add_vias(b, [v for v in VIAS if (round(v[1], 2), round(v[2], 2)) not in have])
    for t in b.GetTracks():
        if t.Type() == pcbnew.PCB_VIA_T and t.GetWidth(pcbnew.F_Cu) < pcbnew.FromMM(0.5):
            t.SetDrill(pcbnew.FromMM(0.2))  # the router's 0.45 mm vias come back with the class drill
        elif t.Type() == pcbnew.PCB_TRACE_T and t.GetWidth() < pcbnew.FromMM(0.15):
            t.SetWidth(pcbnew.FromMM(0.15))  # the router necks down at tight pads: back to the 0.15 mm minimum
    fill(b)
    stitch(b)
    fill(b)
    b.Save(path)


def fill(b):
    import pcbnew
    b.BuildConnectivity()               # else the island removal works from stale connections
    pcbnew.ZONE_FILLER(b).Fill(b.Zones())


def stitch(b, r=0.3):
    """Stitching vias (0.6/0.3) on a grid wherever the layers below are the right pours with room around: GND on
    all four layers (3 mm grid), and the bus and the sensed pack where F and In2 both carry them (2 mm grid), so the
    outer pours and the In2 planes share the current and no pour island is left on its own."""
    import math
    import pcbnew
    mm = pcbnew.FromMM
    F, I1, I2, B = pcbnew.F_Cu, pcbnew.In1_Cu, pcbnew.In2_Cu, pcbnew.B_Cu
    fills = {}
    for z in b.Zones():
        if not z.GetIsRuleArea():
            for layer in (F, I1, I2, B):
                if z.IsOnLayer(layer):
                    fills.setdefault((z.GetNetname()[1:], layer), []).append(z.GetFilledPolysList(layer))
    holes = [(v.GetPosition(), v.GetDrillValue()) for v in b.GetTracks() if v.Type() == pcbnew.PCB_VIA_T]
    holes += [(p.GetPosition(), max(p.GetDrillSize().x, p.GetDrillSize().y)) for f in b.GetFootprints()
              for p in f.Pads() if p.GetDrillSize().x > 0]
    ring = [(math.cos(a * math.pi / 4) * (r + 0.2), math.sin(a * math.pi / 4) * (r + 0.2)) for a in range(8)] + [(0, 0)]
    inside = lambda key, pts: any(all(f.Contains(q) for q in pts) for f in fills.get(key, []))
    added = []
    for net, layers, step in (("GND", {F: "GND", I1: "GND", I2: "GND", B: "GND"}, 3.0),
                              ("MBUS", {F: "MBUS", I1: "GND", I2: "MBUS", B: "GND"}, 2.0),
                              ("PACK_SENSED", {F: "PACK_SENSED", I1: "GND", I2: "PACK_SENSED", B: "GND"}, 2.0)):
        y = 2.0
        while y < H - 1.5:
            x = 2.0
            while x < W - 1.5:
                pts = [pcbnew.VECTOR2I(mm(x + dx), mm(y + dy)) for dx, dy in ring]
                c = pts[-1]
                if all(inside((n, layer), pts) for layer, n in layers.items()) and \
                        all((c - h).EuclideanNorm() > mm(0.15 + 0.25) + d / 2 for h, d in holes):
                    added.append((net, x, y))
                    holes.append((c, mm(0.3)))
                x += step
            y += step
    fills = {layer: fills[("GND", layer)][0] for layer in (F, I1, I2, B)}
    gnd_added = [a for a in added if a[0] == "GND"]
    # an outer pour fragment with no via in it yet gets one small via (0.45/0.2) where the layer below is GND too
    small = [(math.cos(a * math.pi / 4) * 0.275, math.sin(a * math.pi / 4) * 0.275) for a in range(8)] + [(0, 0)]
    gnd = [p.GetPosition() for p in (v for v in b.GetTracks() if v.Type() == pcbnew.PCB_VIA_T and v.GetNetname() == "/GND")]
    gnd += [pcbnew.VECTOR2I(mm(x), mm(y)) for _, x, y in gnd_added]
    gnd += [p.GetPosition() for f in b.GetFootprints() for p in f.Pads() if p.GetNetname() == "/GND" and p.GetDrillSize().x]
    for layer, other in ((pcbnew.F_Cu, pcbnew.B_Cu), (pcbnew.B_Cu, pcbnew.F_Cu)):
        f = fills[layer]
        for i in range(f.OutlineCount()):
            if any(f.Contains(g, i) for g in gnd):
                continue
            bb = f.Outline(i).BBox()
            done = False
            for yy in range(bb.GetTop(), bb.GetBottom(), mm(0.1)):
                for xx in range(bb.GetLeft(), bb.GetRight(), mm(0.1)):
                    pts = [pcbnew.VECTOR2I(xx + mm(dx), yy + mm(dy)) for dx, dy in small]
                    c = pts[-1]
                    if all(f.Contains(q, i) for q in pts) and all(fills[pcbnew.In1_Cu].Contains(q) for q in pts) and \
                            all(fills[other].Contains(q) for q in pts) and \
                            all((c - h).EuclideanNorm() > mm(0.15 + 0.25) + d / 2 for h, d in holes):
                        added.append(("GND", pcbnew.ToMM(xx), pcbnew.ToMM(yy), 0.45, 0.2))
                        holes.append((c, mm(0.2)))
                        done = True
                        break
                if done:
                    break
            if not done:
                print("no room for a via in the GND fragment at", pcbnew.ToMM(bb.GetCenter().x), pcbnew.ToMM(bb.GetCenter().y))
    for name, x, y, *size in added:
        dia, drill = size or (2 * r, 0.3)
        v = pcbnew.PCB_VIA(b)
        v.SetPosition(pcbnew.VECTOR2I(mm(x), mm(y)))
        v.SetWidth(mm(dia))
        v.SetDrill(mm(drill))
        v.SetNet(b.FindNet("/" + name))
        b.Add(v)
    print("stitching vias:", len(added))


def fab():
    """Fabrication files in fab/: Gerbers + Excellon drill, BOM (CSV), pick-and-place (CSV, both sides), assembly
    drawings (the designators are on the Fab layers)."""
    import shutil
    import subprocess
    cli, out = "/Applications/KiCad/KiCad.app/Contents/MacOS/kicad-cli", os.path.join(HERE, "fab")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(os.path.join(out, "gerber"))
    pcb, sch = os.path.join(HERE, "power.kicad_pcb"), os.path.join(HERE, "power.kicad_sch")
    layers = "F.Cu,In1.Cu,In2.Cu,B.Cu,F.Paste,B.Paste,F.Silkscreen,B.Silkscreen,F.Mask,B.Mask,Edge.Cuts"
    for cmd in (["pcb", "export", "gerbers", "--layers", layers, "--subtract-soldermask", "-o", out + "/gerber/", pcb],
                ["pcb", "export", "drill", "--format", "excellon", "--excellon-separate-th", "--generate-map",
                 "--map-format", "pdf", "-o", out + "/gerber/", pcb],
                ["pcb", "export", "pos", "--format", "csv", "--units", "mm", "--side", "both", "--exclude-dnp",
                 "-o", out + "/power-pos.csv", pcb],
                ["pcb", "export", "pdf", "--layers", "F.Fab,F.Courtyard,Edge.Cuts", "--mode-single",
                 "-o", out + "/power-assembly-top.pdf", pcb],
                ["pcb", "export", "pdf", "--layers", "B.Fab,B.Courtyard,Edge.Cuts", "--mode-single", "--mirror",
                 "-o", out + "/power-assembly-bottom.pdf", pcb],
                ["sch", "export", "bom", "--fields", "Reference,Value,Footprint,QUANTITY", "--labels",
                 "Refs,Value,Footprint,Qty", "--group-by", "Value,Footprint", "-o", out + "/power-bom.csv", sch]):
        subprocess.run([cli, *cmd], check=True, stdout=subprocess.DEVNULL)


if __name__ == "__main__":
    if sys.argv[1:2] == ["route"]:
        route(sys.argv[2])
        raise SystemExit
    if sys.argv[1:2] == ["fab"]:
        fab()
        raise SystemExit
    write_sch()
    write_tables()
    try:
        import pcbnew  # noqa: F401
    except ImportError:
        print("no pcbnew: schematic and tables only")
    else:
        write_pcb()
