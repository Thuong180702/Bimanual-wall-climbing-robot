"""Summarize synchronized, real bench measurements. Positive pack current = discharge.
brake_v and brake_a are measured across/through the resistor, positive for dissipation.
Example: python3 electrical/power_capture.py capture.csv
"""
import argparse
import csv
import json
import math

FIELDS = ('time_s', 'pack_v', 'pack_a', 'driver_v', 'brake_v', 'brake_a', 'aux12_v')


def summarize(stream):
    reader = csv.DictReader(stream)
    if not reader.fieldnames or not set(FIELDS).issubset(reader.fieldnames):
        raise ValueError('Required columns: ' + ','.join(FIELDS))
    samples = []
    for row in reader:
        t, vp, ip, vd, vb, ib, aux = (float(row[key]) for key in FIELDS)
        if not all(math.isfinite(x) for x in (t, vp, ip, vd, vb, ib, aux)):
            raise ValueError(f'Non-finite value at line {reader.line_num}')
        if min(vp, vd, aux) < 0 or (samples and t <= samples[-1][0]):
            raise ValueError(f'Check polarity or timestamp at line {reader.line_num}')
        samples.append((t, vp, ip, vd, vb * ib, aux))
    if len(samples) < 2:
        raise ValueError('At least two samples required')
    # Trapezoidal integration of sampled power and squared current.
    i2t = energy = 0
    gaps = []
    for prev, curr in zip(samples, samples[1:]):
        dt = curr[0] - prev[0]
        gaps.append(dt)
        i2t += dt * (prev[2]**2 + curr[2]**2) / 2
        energy += dt * (prev[4] + curr[4]) / 2
    ts, _, current, driver, brake, aux = zip(*samples)
    return dict(samples=len(ts), duration_s=ts[-1]-ts[0], largest_sample_gap_s=max(gaps),
                discharge_peak_A=max(0, max(current)), charge_peak_A=max(0, -min(current)),
                pack_rms_A=math.sqrt(i2t/(ts[-1]-ts[0])), pack_I2t_A2s=i2t,
                far_driver_peak_V=max(driver), aux_min_V=min(aux), brake_peak_W=max(brake),
                brake_energy_J=energy)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=argparse.FileType('r'))
    print(json.dumps(summarize(parser.parse_args().capture), indent=2))
