import ngsolve as ng, numpy as np,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from real.torso import ANCHOR
AX,AZ=ANCHOR  # the beam's axis (x, z), mm
from netgen.occ import OCCGeometry
from pyngcore import SetNumThreads
SetNumThreads(3)
geom=OCCGeometry(sys.argv[1])
is_beam="crossbeam" in sys.argv[1]
# Optional effective stiffness [N/mm] for each individual top/back bolt
# acting relative to a rigid mating plate. 0 reproduces sole-support case.
bolt_stiffness=float(sys.argv[2]) if len(sys.argv)>2 else None
assert bolt_stiffness is None or (bolt_stiffness >= 0 and not is_beam)
joint_areas={}
shape=geom.shape
for face in shape.faces:
 c=face.center
 if is_beam:
  if abs(c[1])>65 and abs(c[0]-AX)<1 and abs(c[2]-AZ)<1: face.name='base'
  if abs(c[1])<.1 and abs(c[0]-AX)<.1 and abs(c[2]-AZ)<.1 and 1200<face.mass<1650: face.name='eye'
 else:
  if abs(c[2]-260)<.002: face.name='base'
  if (abs(c[1]-86)<.1 and abs(c[2]-521)<.1 and 130<face.mass<134) or (abs(c[1]-84)<.2 and c[0]<-86 and 40<face.mass<90 and min(abs(c[2]-z) for z in (300,350,400,450,480))<.2):
   if bolt_stiffness is None:
    face.name='base'
   else:
    label=f'joint{len(joint_areas)}'
    joint_areas[label]=face.mass
    face.name=label
 if not is_beam and abs(c[0]-AX)<.2 and abs(c[2]-AZ)<.2 and (280<face.mass<330 or 565<face.mass<600 or 250<face.mass<275): face.name='eye'
geom=OCCGeometry(shape)
for h in (4,3):
 m=ng.Mesh(geom.GenerateMesh(maxh=h,curvaturesafety=1))
 eye=m.Boundaries('eye');base=m.Boundaries('base')
 ae=ng.Integrate(1,m,definedon=eye);ab=ng.Integrate(1,m,definedon=base)
 print('areas',ae,ab,flush=True);assert ae>250 and ab>500
 V=ng.VectorH1(m,order=2,dirichlet='base');u,v=V.TnT()
 E,nu=71700,.33;mu=E/(2*(1+nu));la=2*mu*nu/(1-2*nu)
 def stress(u):
  e=ng.Sym(ng.Grad(u));return 2*mu*e+la*ng.Trace(e)*ng.Id(3)
 a=ng.BilinearForm(V,symmetric=True);a+=ng.InnerProduct(stress(u),ng.Sym(ng.Grad(v)))*ng.dx
 if bolt_stiffness is not None:
  assert len(joint_areas)>=5, joint_areas
  for name,area in joint_areas.items():
   a += (bolt_stiffness/area)*ng.InnerProduct(u,v)*ng.ds(name)
 xyz=np.array([v.point for v in m.vertices]);cells=np.array([[v.nr for v in e.vertices] for e in m.Elements(ng.VOL)]);t=xyz[cells];ct=t.mean(1);vol=abs(np.linalg.det(t[:,1:]-t[:,:1]))/6
 with ng.TaskManager():
  a.Assemble();inv=a.mat.Inverse(V.FreeDofs(),inverse='sparsecholesky')
  for direction in ((0,0,1),(-.5,0,.866),(0,-.5,.866)):
   load=3531.6*np.array(direction)/np.linalg.norm(direction)
   if not is_beam: load[[0,2]] *= .5  # central lift, one frame takes all axial thrust
   w=ng.IfPos(ng.z-AZ,(ng.z-AZ)/8.5,0);area=ng.Integrate(w,m,definedon=eye)
   f=ng.LinearForm(V);f+=w*ng.InnerProduct(ng.CF(tuple(load)),v)/area*ng.ds(definedon=eye);f.Assemble()
   sol=ng.GridFunction(V);sol.vec.data=inv*f.vec
   dev=stress(sol)-ng.Trace(stress(sol))/3*ng.Id(3);vm=ng.sqrt(1.5*ng.InnerProduct(dev,dev))(m(*ct.T)).ravel()
   mask=(ct[:,2]>265)&(np.hypot(ct[:,1] if is_beam else ct[:,0]-AX,ct[:,2]-AZ)>12.5)
   order=np.argsort(vm[mask]);cw=np.cumsum(vol[mask][order]);print(h,direction,round(1.4*np.interp(.995*cw[-1],cw,vm[mask][order]),2),round(max(vm[mask]),2),flush=True)
