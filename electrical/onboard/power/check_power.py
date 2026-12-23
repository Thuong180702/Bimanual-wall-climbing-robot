"""Does the power board work, not only pass ERC? Checks the values in make_power.py against simple time-domain models:
the main switch holds itself on, the bus precharges under the drivers' standby draw, the brake chopper runs at a sane
frequency and holds the bus, and the XT connectors carry + on the + blade.

    python3 check_power.py
"""
import re

from make_power import PARTS

V = {r: v for r, v, *_ in PARTS}
NET = {(r, p[0]): p[2] for r, _, _, _, ps in PARTS for p in ps}


def val(ref):
    """'2.2M 1%' -> 2.2e6, '100u 63V ...' -> 1e-4"""
    n, u = re.match(r"([\d.]+)([pnumkMR]?)", V[ref]).groups()
    return float(n) * {"p": 1e-12, "n": 1e-9, "u": 1e-6, "m": 1e-3, "": 1, "R": 1, "k": 1e3, "M": 1e6}[u]


def gate_supply(r, pump=15e-6, leak=1e-6, vcc=11.3):
    """LTC7001 at 100 % on: the pump (15 uA at worst) against R25 and the leakage (6 gates, D4). Volts it settles at."""
    c, v = val("C30"), vcc - 0.7
    for _ in range(60000):                                  # 60 s in 1 ms steps
        v = min(12.0, v + (pump - leak - v / r) / c * 1e-3)
    return v


def precharge(r, load, vb=50.4, cbus=29 * 470e-6):
    """Bus voltage after 1.5 s through D1 and the resistors; the drivers draw constant power above 12 V."""
    v, dt, peak = 0.0, 1e-5, 0.0
    for k in range(150000):
        i = max(0.0, (vb - 0.8 - v) / r)
        peak = max(peak, i * i * r)
        v += (i - (load / v if v > 12 else 0)) / cbus * dt
        if k == 10000:
            v100 = v
    return v100, v, peak


def chopper(regen, lwire, dt=2e-8, t_end=2.5e-3):
    """Drivers' capacitors behind the limb wires feed the board; comparator on the filtered divider. Hz, V, V."""
    cb, cd, rb, rw = sum(val(c) for c in ("C33", "C34", "C35")), 13e-3, 2.2, 5e-3
    esr = 19e-3 / 3
    rt, rd, rh, cf = val("R18") + val("R19"), val("R20"), val("R21"), val("C36")
    vd, vc, il, vf, on, n = 51.2, 51.2, 0.0, 2.45, False, 0
    lo, hi, k0 = 99.0, 0.0, int(t_end / dt / 4)
    for k in range(int(t_end / dt)):
        ib = 0.0
        vbus = vc + esr * il
        if on:                                              # il - ib through the capacitor's ESR
            vbus = (vc + esr * il) / (1 + esr / rb)
            ib = vbus / rb
        vc += (il - ib) / cb * dt
        il += (vd - rw * il - vbus) / lwire * dt
        vd += (regen - il) / cd * dt
        vf += ((vbus - vf) / rt - vf / rd + ((5.0 if on else 0.0) - vf) / rh) / cf * dt
        if (vf > 2.5) != on:
            on = not on
            n += on and k > k0
        if k > k0:
            lo, hi = min(lo, vbus), max(hi, vbus)
    return n / (t_end * 0.75), lo, hi


def main():
    v = gate_supply(val("R25"))
    print(f"main switch: gate supply holds {v:.1f} V with R25 = {V['R25']} (10k: {gate_supply(10e3):.1f} V)")
    assert v > 9.0
    r = val("R43") * val("R51") / (val("R43") + val("R51"))
    for load in (0, 15, 29):
        v100, end, peak = precharge(r, load)
        print(f"precharge {r:.0f} ohm, drivers {load} W: {v100:.1f} V at 100 ms, {end:.1f} V at 1.5 s "
              f"(difference {50.4 - end:.1f} V), {peak / 2:.0f} W peak in each resistor")
        assert v100 > 10 and 50.4 - end < 10 and peak / 2 < 120
    for regen in (3, 10, 20):
        for lw in (0.3e-6, 1e-6):
            f, lo, hi = chopper(regen, lw)
            print(f"chopper, {regen} A back from the drivers, {lw * 1e6:.1f} uH: {f / 1e3:.1f} kHz, bus {lo:.1f}..{hi:.1f} V")
            assert f < 30e3 and hi < 52.0
    for j in ("J7", "J8"):                                  # AMASS PW: pad 1 "-", pad 2 "+"
        assert NET[j, "1"] == "GND" and NET[j, "2"] != "GND", j
    print("ok")


if __name__ == "__main__":
    main()
