"""Pawl 3-D elasticity with compression-only heel and pivot supports (N, mm)."""
import sys

import ngsolve as ng
import numpy as np
from netgen.occ import OCCGeometry, Pnt, Vertex
from pyngcore import SetNumThreads

SetNumThreads(2)
body = OCCGeometry(sys.argv[1]).shape
for name, xyz in {"nose":(-21.15828778,228,-71.7408871),
                  "heel":(-33.5,228,-41), "pivot":(-36,228,-54)}.items():
    found = [f for f in body.faces if f.Distance(Vertex(Pnt(*xyz))) < 1e-6]
    assert len(found) == 1
    found[0].name = name

for h in map(float,sys.argv[2:]):
    mesh = ng.Mesh(OCCGeometry(body).GenerateMesh(maxh=h, curvaturesafety=2))
    mesh.Curve(2)
    V = ng.VectorH1(mesh,order=2)
    u,v = V.TnT()
    free = V.FreeDofs()
    vertices = np.array([v.point for v in mesh.vertices])
    # Remove rigid axial translation, with the locating node between the cheeks.
    centre = np.argmin(np.linalg.norm(vertices-[-30,228,-54],axis=1))
    free[int(len(free)//3+centre)] = False
    E,nu = 210000,.30
    def stress(w):
        e = ng.Sym(ng.Grad(w))
        return E/(1+nu)*e+E*nu/((1+nu)*(1-2*nu))*ng.Trace(e)*ng.Id(3)
    x,y,z=ng.x,ng.y,ng.z
    load = ng.CF((.72960717,0,.68386649))
    nose = mesh.Boundaries("nose")
    # Restrict to the tooth's 23 mm common width and R31.9..34 loaded flank.
    rad = ng.sqrt(x*x+(z+97)**2)
    mask = ng.IfPos(y-239,0,ng.IfPos(rad-34,0,ng.IfPos(rad-31.9,1,0)))
    moment = ng.Integrate(mask*((z+97)*load[0]-x*load[2]),mesh,definedon=nose,order=10)
    pressure = 153271.44/moment
    f=ng.LinearForm(V)
    f+=mask*pressure*ng.InnerProduct(load,v)*ng.ds(definedon=nose)
    f.Assemble()
    normal=ng.specialcf.normal(3)
    radial=ng.CF((-(x+30)/6,0,-(z+54)/6))
    heel_normal=ng.CF((-1,0,0))
    pen=200000.
    sol=ng.GridFunction(V)
    for iteration in range(10):
        K=ng.BilinearForm(V,symmetric=True)
        K+=ng.InnerProduct(stress(u),ng.Sym(ng.Grad(v)))*ng.dx
        for name,n in (("heel",heel_normal),("pivot",radial)):
            active = 1 if iteration==0 else ng.IfPos(ng.InnerProduct(n,sol),1,0)
            K+=pen*active*ng.InnerProduct(u,n)*ng.InnerProduct(v,n)*ng.ds(definedon=mesh.Boundaries(name))
        K.Assemble()
        sol.vec.data = K.mat.Inverse(free,inverse="sparsecholesky")*f.vec
        heel=ng.Integrate(pen*ng.IfPos(-sol[0],-sol[0],0),mesh,definedon=mesh.Boundaries("heel"))
        if iteration>1 and abs(heel-last)<.1: break
        last=heel
    cells=np.array([[v.nr for v in el.vertices] for el in mesh.Elements(ng.VOL)])
    c=vertices[cells].mean(axis=1)
    points=mesh(*c.T)
    s=stress(sol)
    dev=s-ng.Trace(s)/3*ng.Id(3)
    vm=np.asarray(ng.sqrt(1.5*ng.InnerProduct(dev,dev))(points)).ravel()
    # Report local centroid extreme independently from bulk percentile.
    vol=abs(np.linalg.det(vertices[cells][:,1:]-vertices[cells][:,:1]))/6
    order=np.argsort(vm); sums=np.cumsum(vol[order])
    print(h, len(c), iteration+1, f"{pressure:.2f}", f"{heel:.1f}",
          f"{np.interp(.995*sums[-1],sums,vm[order]):.2f}", f"{vm.max():.2f}",flush=True)
