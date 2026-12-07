"""Single-tooth plane-stress calculation on the filleted CAD profile, N/mm/MPa.

Export with the CAD Python, solve with NGSolve. The mid-width model fixes the
sector below R27.5. Per-tooth force is normalized to the specified torque.
"""
import argparse
import math
from pathlib import Path
import sys

import numpy as np


def export(path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from real import arm as A
    A.bd.export_step(A.bd.Pos(0, -A.FZ) * A.ratchet_profile(), str(path))


def solve(path, sizes):
    import ngsolve as ng
    from netgen.occ import OCCGeometry
    from pyngcore import SetNumThreads
    SetNumThreads(2)
    s = OCCGeometry(str(path)).shape
    angles = range(80, 140, 5)
    for a in angles:
        edges = [e for e in s.edges if 2 < e.mass < 2.9 and
                 abs(math.degrees(math.atan2(e.center[1], e.center[0])) - (a+.17)) < .15]
        assert len(edges) == 1, (a, edges)
        edges[0].name = f"flank{a}"
    torque = 120 * 3 * 9.81 * 43.4
    width = 23.0
    radius = ng.sqrt(ng.x**2 + ng.y**2)
    for h in sizes:
        mesh = ng.Mesh(OCCGeometry(s, dim=2).GenerateMesh(maxh=h, curvaturesafety=2))
        mesh.Curve(3)
        coords = np.array([v.point[:2] for v in mesh.vertices])
        edges = np.array([[v.nr for v in edge.vertices] for edge in mesh.edges])
        dofs = np.vstack((coords,coords[edges].mean(axis=1)))
        V = ng.VectorH1(mesh, order=2)
        u,v = V.TnT()
        free = V.FreeDofs()
        assert len(free) == 2*len(dofs)
        for i in np.flatnonzero(np.tile(np.linalg.norm(dofs,axis=1) < 27.5,2)):
            free[int(i)] = False
        E, nu = 210000, .3
        def sigma(w):
            e = ng.Sym(ng.Grad(w))
            return E/(1+nu)*e + E*nu/(1-nu**2)*ng.Trace(e)*ng.Id(2)
        K = ng.BilinearForm(V,symmetric=True)
        K += ng.InnerProduct(sigma(u),ng.Sym(ng.Grad(v)))*ng.dx
        K.Assemble()
        inv = K.mat.Inverse(free,inverse="sparsecholesky")
        cells = np.array([[v.nr for v in e.vertices] for e in mesh.Elements(ng.VOL)])
        centroids = coords[cells].mean(axis=1)
        radii = np.linalg.norm(centroids,axis=1)
        theta = np.degrees(np.arctan2(centroids[:,1],centroids[:,0]))
        for angle in angles:
            reg = mesh.Boundaries(f"flank{angle}")
            # Use uniform pressure on the straight part of the actual loaded flank.
            a,b = np.radians([angle,angle+.30])
            dx,dy = 34*np.array([np.cos(b),np.sin(b)])-31*np.array([np.cos(a),np.sin(a)])
            normal = ng.CF((-dy,dx))/math.hypot(dx,dy)
            mask = ng.IfPos(radius-31.9,1,0)
            lever_integral = ng.Integrate(mask*(ng.x*normal[1]-ng.y*normal[0]),mesh,definedon=reg,order=8)
            pressure = torque/(width*lever_integral)
            f = ng.LinearForm(V)
            f += mask*pressure*ng.InnerProduct(normal,v)*ng.ds(definedon=reg)
            f.Assemble()
            sol = ng.GridFunction(V)
            sol.vec.data = inv*f.vec
            st = sigma(sol)
            vm = ng.sqrt(st[0,0]**2-st[0,0]*st[1,1]+st[1,1]**2+3*st[0,1]**2)
            near = (radii>29)&(radii<32.2)&(theta>angle-2)&(theta<angle+6)
            peak = np.max(vm(mesh(*centroids[near].T)))
            print(f"{h},{angle},{pressure:.2f},{peak:.2f}",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["export","solve"])
    p.add_argument("file",type=Path)
    p.add_argument("--sizes",type=float,nargs="+",default=[.45,.27,.15])
    args=p.parse_args()
    if args.action=="export":
        export(args.file)
    else:
        solve(args.file,args.sizes)
