import sys, json, numpy as np
from pathlib import Path
import ngsolve as ng
from netgen.occ import OCCGeometry, Box, Pnt, Glue
from pyngcore import SetNumThreads
from scipy.spatial import cKDTree
SetNumThreads(3)
s=OCCGeometry(sys.argv[1]).shape
# Imprint independent bearing pads in the flat face. Their sides are internal interfaces;
# the external top faces alone receive normal traction.
width=float(sys.argv[2]); cuts=[];names=[]
stations = (-21,-35, -43.4 if width==1 else -41.9)
for x in stations:
 for k,(y0,y1) in enumerate(((177,207),(207,237))):
  cut=Box(Pnt(x-width/2,y0,-197),Pnt(x+width/2,y1,-194))*s
  name=f'p{round(10*abs(x))}_{k}';names.append(name)
  for face in cut.faces:
   if abs(face.center[2]+195)<1e-5:face.name=name
  cuts.append(cut)
body=s
for c in cuts:body=body-c
geom=OCCGeometry(Glue([body,*cuts]))
def run(h):
 m=ng.Mesh(geom.GenerateMesh(maxh=h,curvaturesafety=1,optsteps3d=2))
 coords=np.array([v.point for v in m.vertices]);ed=np.array([[v.nr for v in e.vertices] for e in m.edges]);pc=np.vstack((coords,coords[ed].mean(1)))
 V=ng.VectorH1(m,order=2);u,v=V.TnT();free=V.FreeDofs();x,y,z=pc.T
 fixed=(np.hypot(x,z+97)<=26.00001)&(y>=200.5)&(y<=202.5)
 assert len(free)==3*len(pc)
 for i in np.flatnonzero(np.tile(fixed,3)):free[int(i)]=False
 E,nu=71700,.33;mu=E/2/(1+nu);lam=2*mu*nu/(1-2*nu)
 def sig(u):
  e=ng.Sym(ng.Grad(u));return 2*mu*e+lam*ng.Trace(e)*ng.Id(3)
 a=ng.BilinearForm(V,symmetric=True);a+=ng.InnerProduct(sig(u),ng.Sym(ng.Grad(v)))*ng.dx
 cells=np.array([[v.nr for v in e.vertices] for e in m.Elements(ng.VOL)]);t=coords[cells];ct=t.mean(1);vol=abs(np.linalg.det(t[:,1:]-t[:,:1]))/6
 with ng.TaskManager():
  a.Assemble();inv=a.mat.Inverse(free,inverse='sparsecholesky')
  for xc in stations:
   for halves in ((0,1),(0,),(1,)):
    tag='|'.join(f'p{round(10*abs(xc))}_{i}' for i in halves);reg=m.Boundaries(tag)
    area=ng.Integrate(ng.CF(1),m,definedon=reg)
    assert np.isclose(area,width*30*len(halves)),(area,tag)
    ctr=[ng.Integrate(w,m,definedon=reg)/area for w in (ng.x,ng.y,ng.z)]
    f=ng.LinearForm(V);f+=-(120 * 3 * 9.81)/area*v[2]*ng.ds(definedon=reg);f.Assemble()
    sol=ng.GridFunction(V);sol.vec.data=inv*f.vec
    dev=sig(sol)-ng.Trace(sig(sol))/3*ng.Id(3);vm=ng.sqrt(1.5*ng.InnerProduct(dev,dev))(m(*ct.T)).ravel()
    # Exact distance to loaded rectangular patch; fixed nodes excluded per project method.
    yl=177+30*min(halves);yh=207+30*max(halves)
    dist=np.sqrt(np.maximum(abs(ct[:,0]-xc)-width/2,0)**2+np.maximum.reduce([yl-ct[:,1],ct[:,1]-yh,np.zeros(len(ct))])**2+(ct[:,2]+195)**2)
    far=(dist>4)&(cKDTree(pc[fixed]).query(ct)[0]>4)
    idx=np.argsort(vm[far]);cw=np.cumsum(vol[far][idx]);metric=1.4*np.interp(.995*cw[-1],cw,vm[far][idx])
    print(json.dumps(dict(width=width,h=h,xc=xc,span=[yl,yh],area=area,centroid=ctr,n=len(t),stress=metric,disp=abs(sol.vec.FV().NumPy().reshape(3,-1)[:,:len(coords)]).max())),flush=True)
for h in map(float,sys.argv[3:]):run(h)
