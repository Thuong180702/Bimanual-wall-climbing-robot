"""Boundary-fitted quadratic tetrahedra for the six structural review cases.

Export with the project Python, then solve with Python containing ngsolve and scipy.
Both stages use the same STEP and load manifest, in mm, N and N.mm.

    python cad/tools/real_convergence.py export /tmp/robot-mesh --mass-kg 118
    python cad/tools/real_convergence.py solve /tmp/robot-mesh --sizes 9 6 4
"""
import argparse
import functools
import hashlib
import json
from pathlib import Path

PARTS = ("humerus", "thigh", "upper arm", "shoulder bracket", "pelvis", "hip yaw link")


def export(directory, parts, mass):
    import numpy as np
    from cadgen import build123d as bd
    from real_stress import cases
    from quote_hands import check_export
    directory.mkdir(parents=True, exist_ok=True)
    definitions = cases(mass)
    for name in parts:
        make, fixed, loads = definitions[name]
        solids = make().solids()
        part = functools.reduce(lambda a, b: a + b, solids)
        if len(part.solids()) != 1 or not part.is_valid:
            raise ValueError(f"{name}: expected one valid connected load-bearing body")
        base = directory / name.replace(" ", "-")
        step = base.with_suffix(".step")
        bd.export_step(part, str(step))
        check_export(part, step)
        record = dict(name=name, mass_kg=mass, sha256=hashlib.sha256(step.read_bytes()).hexdigest(),
                      fixed=fixed.regions, loads=[dict(regions=region.regions,
                      force=np.asarray(force).tolist(), moment=np.asarray(moment).tolist())
                      for region, force, moment in loads])
        base.with_suffix(".json").write_text(json.dumps(record, indent=2))


def solve(mesh, case):
    import ngsolve as ng
    import numpy as np
    from scipy.spatial import cKDTree
    axes = (ng.x, ng.y, ng.z)
    position = ng.CF(axes)
    coords = np.array([v.point for v in mesh.vertices])
    edges = np.array([[v.nr for v in edge.vertices] for edge in mesh.edges])
    # With scalar hierarchical H1 of order 2 there is one function per vertex and edge.
    locations = np.vstack((coords, coords[edges].mean(axis=1)))

    def nodes(regions):
        selected = np.zeros(len(locations), bool)
        for r in regions:
            axis = r["axis"]
            d = locations - r["centre"]
            radius = np.linalg.norm(np.delete(d, axis, axis=1), axis=1)
            x = locations[:, axis]
            selected |= ((x >= r["low"] - 1e-5) & (x <= r["high"] + 1e-5)
                         & (radius >= r["inner"] - 1e-5) & (radius <= r["outer"] + 1e-5))
        return selected

    def surface_mask(regions):
        mask = 0
        for r in regions:
            axis = r["axis"]
            rad2 = sum((axes[i] - r["centre"][i])**2 for i in range(3) if i != axis)
            inside = 1
            for margin in (rad2 - r["inner"]**2, r["outer"]**2 - rad2,
                           axes[axis] - r["low"], r["high"] - axes[axis]):
                inside *= ng.IfPos(margin + 1e-5, 1, 0)
            mask += inside
        return ng.IfPos(mask - 0.5, 1, 0)

    fes = ng.VectorH1(mesh, order=2)
    u, v = fes.TnT()
    young, poisson = 71700., 0.33
    mu = young / (2 * (1 + poisson))
    lam = 2 * mu * poisson / (1 - 2 * poisson)

    def stress(displacement):
        strain = ng.Sym(ng.Grad(displacement))
        return 2 * mu * strain + lam * ng.Trace(strain) * ng.Id(3)

    stiffness = ng.BilinearForm(fes, symmetric=True)
    stiffness += ng.InnerProduct(stress(u), ng.Sym(ng.Grad(v))) * ng.dx
    rhs = ng.LinearForm(fes)
    free = fes.FreeDofs()
    marked = nodes(case["fixed"])
    if len(free) != 3 * len(marked) or not marked.any():
        raise ValueError("Unexpected quadratic DOF layout or empty fixture")
    for dof in np.flatnonzero(np.tile(marked, 3)):
        free[int(dof)] = False
    for load in case["loads"]:
        mask = surface_mask(load["regions"])
        marked |= nodes(load["regions"])

        def integrate(field):
            return ng.Integrate(mask * field, mesh, ng.BND, order=8)

        area = integrate(1)
        if area <= 0:
            raise ValueError("Empty traction patch")
        arm = position - ng.CF(tuple(integrate(x) / area for x in axes))
        inertia = np.array([[integrate((ng.InnerProduct(arm, arm) if i == j else 0)
                           - arm[i] * arm[j]) for j in range(3)] for i in range(3)])
        traction = ng.CF(tuple(np.array(load["force"]) / area)) + ng.Cross(
            ng.CF(tuple(np.linalg.solve(inertia, load["moment"]))), arm)
        for field, expected in [(traction, load["force"]), (ng.Cross(arm, traction), load["moment"])]:
            if not np.allclose([integrate(field[i]) for i in range(3)], expected, atol=1e-5):
                raise ValueError("Applied traction did not recover the requested force and moment")
        rhs += mask * ng.InnerProduct(traction, v) * ng.ds(bonus_intorder=6)
    with ng.TaskManager():
        stiffness.Assemble()
        rhs.Assemble()
        sol = ng.GridFunction(fes)
        sol.vec.data = stiffness.mat.Inverse(free, inverse="sparsecholesky") * rhs.vec
    cells = np.array([[v.nr for v in e.vertices] for e in mesh.Elements(ng.VOL)])
    tet = coords[cells]
    centroids = tet.mean(axis=1)
    volume = abs(np.linalg.det(tet[:, 1:] - tet[:, :1])) / 6
    dev = stress(sol) - ng.Trace(stress(sol)) / 3 * ng.Id(3)
    vm = ng.sqrt(1.5 * ng.InnerProduct(dev, dev))(mesh(*centroids.T)).ravel()
    far = cKDTree(locations[marked]).query(centroids)[0] > 4
    order = np.argsort(vm[far])
    weights = np.cumsum(volume[far][order])
    stress_mpa = 1.4 * np.interp(0.995 * weights[-1], weights, vm[far][order])
    disp_mm = abs(sol.vec.FV().NumPy().reshape(3, -1)[:, :len(coords)]).max()
    return dict(elements=len(cells), stress_MPa=stress_mpa, displacement_component_mm=disp_mm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["export", "solve"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--parts", nargs="+", choices=PARTS, default=PARTS)
    parser.add_argument("--mass-kg", type=float, default=118)
    parser.add_argument("--sizes", nargs="+", type=float, default=[9, 6, 4])
    args = parser.parse_args()
    if args.action == "export":
        export(args.directory, args.parts, args.mass_kg)
        return
    import ngsolve as ng
    from netgen.occ import OCCGeometry
    from pyngcore import SetNumThreads
    SetNumThreads(3)
    for name in args.parts:
        base = args.directory / name.replace(" ", "-")
        step = base.with_suffix(".step")
        case = json.loads(base.with_suffix(".json").read_text())
        if hashlib.sha256(step.read_bytes()).hexdigest() != case["sha256"]:
            raise ValueError(f"Geometry hash mismatch for {name}")
        for h in args.sizes:
            geom = OCCGeometry(str(step))
            mesh = ng.Mesh(geom.GenerateMesh(maxh=h, curvaturesafety=1., optsteps3d=2))
            print(json.dumps(dict(name=name, maxh_mm=h, **solve(mesh, case))), flush=True)


if __name__ == "__main__":
    main()
