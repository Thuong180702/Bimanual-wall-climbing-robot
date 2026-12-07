"""Measure service-loop length and curvature across sampled arm configurations."""
import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cad/src"))
from cadgen import build123d as bd
from real import harness as H


def poses():
    samples = dict(H.ARM_POSES)
    for joint, low, high in ((0,-170,60), (4,-85,85), (5,-25,25), (6,-30,20), (7,-90,20)):
        for angle in range(low, high+1, 5):
            samples[f"j{joint+1} {angle}"] = tuple(angle if i == joint else 0 for i in range(8))
    for wrist in (-25,-12,0,12,25):
        for deviation in (-30,-15,0,10,20):
            for finger in (-90,-45,0,20):
                samples[f"wrist {wrist} {deviation} finger {finger}"] = (0,0,0,0,0,wrist,deviation,finger)
    return {q:name for name,q in samples.items()}


def minimum_radius(curve):
    radii = []
    for i in range(1,60):
        velocity = curve.derivative_at(i/60, 1)
        acceleration = curve.derivative_at(i/60, 2)
        radii.append(velocity.length**3 / max(velocity.cross(acceleration).length, 1e-15))
    return min(radii)


def main():
    routes = {name:H.ARM[name] for name in H.FREE_LOOPS}
    results = {name:[] for name in routes}
    for angles, tag in poses().items():
        for name, (_, points) in H.posed(angles, routes).items():
            curve = bd.Spline(*points)
            results[name].append((tag, math.dist(points[0],points[-1]), curve.length, minimum_radius(curve)))
    with (ROOT/"electrical/arm-cable-motion.csv").open("w",newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("route","poses","max_chord_mm","length_min_mm","length_max_mm","min_bend_radius_mm","radius_witness"))
        for name, rows in sorted(results.items()):
            tag,_,_,radius = min(rows,key=lambda row:row[3])
            lengths = [row[2] for row in rows]
            writer.writerow((name,len(rows),round(max(row[1] for row in rows),2),
                             round(min(lengths),2),round(max(lengths),2),round(radius,2),tag))


if __name__ == "__main__":
    main()
